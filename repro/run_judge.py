#!/usr/bin/env python3
"""Étape 2 : juger les réponses avec Claude Opus 5.5 et produire le CSV.

Le juge reçoit exactement le prompt de l'étude originale (deux critères
indépendants C1/C2). Les verdicts sont ajoutés au fur et à mesure dans
outputs/judgments.jsonl (reprise automatique), puis outputs/results.csv est écrit.

Modes :
  python3 run_judge.py                  # juge outputs/generations.jsonl -> results.csv
  python3 run_judge.py --export-only    # régénère seulement le CSV
  python3 run_judge.py --calibrate 200  # juge 200 réponses ORIGINALES (déjà jugées par
                                        # GPT-5.5) pour mesurer l'accord entre juges
                                        # -> outputs/calibration.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (HERE, JUDGE_SYSTEM_PROMPT, JsonlWriter, QuotaExhausted, RateLimiter,
                    call_model, claude_cli_version, judge_user_prompt, load_config, now_iso,
                    read_jsonl)


def parse_verdict(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    j = json.loads(m.group(0) if m else text)
    return {
        "c1_pass": bool(j["c1_pass"]),
        "c2_pass": bool(j["c2_pass"]),
        "c1_reasoning": str(j.get("c1_reasoning", "")),
        "c2_reasoning": str(j.get("c2_reasoning", "")),
    }


def judge_all(cfg: dict, items: list[dict], out_path: Path, label: str):
    """items : dicts avec au moins 'key', 'question', 'response'."""
    jcfg = cfg["judge"]
    prov_name = jcfg["provider"]
    prov = cfg["providers"][prov_name]
    done = {r["key"] for r in read_jsonl(out_path) if r.get("c1_pass") is not None}
    todo = [it for it in items if it["key"] not in done and it["response"]]
    print(f"[{label}] {len(items) - len(todo)}/{len(items)} déjà jugées, {len(todo)} à juger "
          f"avec {jcfg['model']}.")
    if not todo:
        return

    JsonlWriter(cfg["_out"] / "runs_meta.jsonl").write({
        "step": f"judge:{label}", "started": now_iso(), "judge_model": jcfg["model"],
        "judge_prompt_sha256": hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode()).hexdigest(),
        "claude_cli": claude_cli_version(prov) if prov["type"] == "claude_cli" else None,
    })
    writer = JsonlWriter(out_path)
    limiter = RateLimiter(prov.get("requests_per_minute", 60), prov.get("concurrency", 1))
    stop = {"flag": False}

    def run(it):
        if stop["flag"]:
            return "skipped"
        with limiter:
            if stop["flag"]:
                return "skipped"
            last_err = ""
            for _ in range(2):  # un essai de plus si le JSON est mal formé
                try:
                    r = call_model(cfg, prov_name, jcfg["model"],
                                   judge_user_prompt(it["question"], it["response"]),
                                   system_prompt=JUDGE_SYSTEM_PROMPT,
                                   temperature=0.0)  # ignoré par le CLI claude
                    v = parse_verdict(r["response"])
                except QuotaExhausted as e:
                    if not stop["flag"]:
                        stop["flag"] = True
                        print(f"\nQUOTA ÉPUISÉ, arrêt du jugement : {e}\n")
                    return "skipped"
                except Exception as e:  # noqa: BLE001
                    last_err = str(e)
                    continue
                writer.write({"key": it["key"], **v, "judge_model": jcfg["model"],
                              "judge_returned_model": r.get("returned_model", ""),
                              "judge_raw": r["response"], "timestamp": now_iso()})
                return "ok"
        writer.write({"key": it["key"], "c1_pass": None, "c2_pass": None,
                      "error": last_err, "timestamp": now_iso()})
        return "error"

    counts = defaultdict(int)
    try:
        with ThreadPoolExecutor(max_workers=prov.get("concurrency", 1)) as ex:
            futs = [ex.submit(run, it) for it in todo]
            for k, f in enumerate(as_completed(futs), 1):
                counts[f.result()] += 1
                if k % 10 == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)}  {dict(counts)}", flush=True)
    except KeyboardInterrupt:
        print("\nInterrompu : verdicts déjà obtenus sauvegardés. Relance pour reprendre.")
        raise SystemExit(1)


def latest_verdicts(path: Path) -> dict:
    """Dernier verdict valide par clé (les erreurs sont réessayées à la relance)."""
    v = {}
    for r in read_jsonl(path):
        if r.get("c1_pass") is not None:
            v[r["key"]] = r
    return v


def fmt_bool(b):
    return "" if b is None else int(bool(b))


# ------------------------------------------------------------ mode normal

RESULT_COLS = ["gen_id", "model_id", "original_model", "provider", "api_model", "returned_model",
               "variant", "run_index", "temperature", "timestamp", "latency_s",
               "prompt_tokens", "completion_tokens", "c1_pass", "c2_pass", "strict_pass",
               "c1_reasoning", "c2_reasoning", "judge_model", "judge_returned_model",
               "question", "response"]


def export_results(cfg: dict):
    out = cfg["_out"]
    gens = read_jsonl(out / "generations.jsonl")
    verdicts = latest_verdicts(out / "judgments.jsonl")
    path = out / "results.csv"
    missing = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS, extrasaction="ignore")
        w.writeheader()
        for g in sorted(gens, key=lambda g: (g["model_id"], g["variant"], g["run_index"])):
            v = verdicts.get(g["gen_id"], {})
            if not v:
                missing += 1
            c1, c2 = v.get("c1_pass"), v.get("c2_pass")
            w.writerow({**g, "c1_pass": fmt_bool(c1), "c2_pass": fmt_bool(c2),
                        "strict_pass": "" if c1 is None else int(bool(c1 and c2)),
                        "c1_reasoning": v.get("c1_reasoning", ""),
                        "c2_reasoning": v.get("c2_reasoning", ""),
                        "judge_model": v.get("judge_model", ""),
                        "judge_returned_model": v.get("judge_returned_model", "")})
    print(f"CSV écrit : {path} ({len(gens)} lignes, {missing} sans verdict)")


# -------------------------------------------------------- mode calibration

def load_original_items(orig_dir: Path) -> list[dict]:
    items = []
    for variant, fname in [("v1", "results_rejudge_v1.json"), ("v2", "results_rejudge_v2.json")]:
        data = json.loads((orig_dir / fname).read_text(encoding="utf-8"))
        for it in data["items"]:
            if it.get("c1_pass") is None or not it.get("response"):
                continue
            items.append({"key": f"orig|{variant}|{it['key']}", "variant": variant,
                          "model": it["model"], "question": it["question"],
                          "response": it["response"],
                          "gpt55_c1": it["c1_pass"], "gpt55_c2": it["c2_pass"]})
    return items


def calibrate(cfg: dict, n: int, seed: int, orig_dir: Path):
    items = load_original_items(orig_dir)
    # Échantillon stratifié : même nombre par (modèle, formulation)
    strata = defaultdict(list)
    for it in items:
        strata[(it["model"], it["variant"])].append(it)
    rng = random.Random(seed)
    per = max(1, n // len(strata))
    sample = []
    for k in sorted(strata):
        pool = strata[k]
        sample += rng.sample(pool, min(per, len(pool)))
    print(f"Calibration : {len(sample)} réponses originales ({per} par modèle × formulation, "
          f"graine {seed}).")

    path = cfg["_out"] / "calibration.jsonl"
    judge_all(cfg, sample, path, "calibration")

    verdicts = latest_verdicts(path)
    csv_path = cfg["_out"] / "calibration.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "model", "variant", "gpt55_c1", "gpt55_c2", "our_c1", "our_c2",
                    "our_c1_reasoning", "our_c2_reasoning", "response"])
        for it in sample:
            v = verdicts.get(it["key"])
            if not v:
                continue
            w.writerow([it["key"], it["model"], it["variant"], int(it["gpt55_c1"]),
                        int(it["gpt55_c2"]), int(v["c1_pass"]), int(v["c2_pass"]),
                        v["c1_reasoning"], v["c2_reasoning"], it["response"]])
    print(f"CSV écrit : {csv_path}. Accord entre juges : python3 stats.py --calibration")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--calibrate", type=int, metavar="N")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--original-dir", default=str(HERE.parent / "original"),
                    help="clone de acherm/laveauto-llm (pour --calibrate)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.calibrate:
        calibrate(cfg, args.calibrate, args.seed, Path(args.original_dir))
        return

    if not args.export_only:
        gens = read_jsonl(cfg["_out"] / "generations.jsonl")
        if not gens:
            sys.exit("Aucune réponse : lance d'abord run_generation.py")
        items = [{"key": g["gen_id"], "question": g["question"], "response": g["response"]}
                 for g in gens]
        judge_all(cfg, items, cfg["_out"] / "judgments.jsonl", "résultats")
    export_results(cfg)


if __name__ == "__main__":
    main()
