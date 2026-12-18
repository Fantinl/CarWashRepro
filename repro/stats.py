#!/usr/bin/env python3
"""Étape 3 : les chiffres.

  python3 stats.py                 # taux C1 / C2 / strict par modèle et formulation,
                                   # comparaison avec l'étude originale, effet de la reformulation
  python3 stats.py --calibration   # accord entre notre juge et GPT-5.5 (juge original)

Écrit aussi outputs/stats_summary.csv (ou outputs/calibration_stats.csv).
Intervalles de confiance : Wilson à 95 %. Comparaison avec l'original : test exact de Fisher.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from common import HERE, load_config

CRITERIA = [("c1", "C1 conclusion"), ("c2", "C2 sans excuse distance"), ("strict", "Strict C1+C2")]


# ---------------------------------------------------------------- outils stats

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """p-valeur bilatérale du test exact de Fisher pour [[a, b], [c, d]]."""
    r1, c1, n = a + b, a + c, a + b + c + d

    def prob(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)

    p_obs = prob(a)
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def cohen_kappa(pairs: list[tuple[int, int]]) -> float:
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f} %"


def ci(lo_hi) -> str:
    lo, hi = lo_hi
    return "" if lo != lo else f"[{100 * lo:.0f}–{100 * hi:.0f}]"


def print_table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
              for i, h in enumerate(headers)]
    line = lambda cells: "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
    print(line(headers))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print(line(r))
    print()


# --------------------------------------------------------- données originales

def load_original_counts(orig_dir: Path) -> dict:
    """{(modèle_original, variante): {'n':, 'c1':, 'c2':, 'strict':}} depuis les re-jugements GPT-5.5."""
    counts = defaultdict(lambda: {"n": 0, "c1": 0, "c2": 0, "strict": 0})
    for variant, fname in [("v1", "results_rejudge_v1.json"), ("v2", "results_rejudge_v2.json")]:
        f = orig_dir / fname
        if not f.exists():
            return {}
        for it in json.loads(f.read_text(encoding="utf-8"))["items"]:
            if it.get("c1_pass") is None:
                continue
            c = counts[(it["model"], variant)]
            c["n"] += 1
            c["c1"] += bool(it["c1_pass"])
            c["c2"] += bool(it["c2_pass"])
            c["strict"] += bool(it["c1_pass"] and it["c2_pass"])
    return dict(counts)


# ---------------------------------------------------------------- résultats

def results_stats(cfg: dict, orig_dir: Path):
    out = cfg["_out"]
    path = out / "results.csv"
    if not path.exists():
        raise SystemExit("outputs/results.csv absent : lance run_judge.py d'abord.")

    ours = defaultdict(lambda: {"n": 0, "c1": 0, "c2": 0, "strict": 0, "unjudged": 0})
    original_of = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c = ours[(r["model_id"], r["variant"])]
            original_of[r["model_id"]] = r["original_model"]
            if r["c1_pass"] == "":
                c["unjudged"] += 1
                continue
            c["n"] += 1
            c["c1"] += int(r["c1_pass"])
            c["c2"] += int(r["c2_pass"])
            c["strict"] += int(r["strict_pass"])

    orig = load_original_counts(orig_dir)
    if not orig:
        print(f"(Données originales introuvables dans {orig_dir} : pas de comparaison.)\n")

    models = sorted({m for m, _ in ours})
    variants = sorted({v for _, v in ours})
    summary = []

    print("## Taux de réussite (IC Wilson 95 %)\n")
    for v in variants:
        print(f"### Formulation {v.upper()} : {cfg['variants'][v]['question']!r}\n")
        rows = []
        for m in models:
            c = ours.get((m, v))
            if not c:
                continue
            row = [m, f"{c['n']}" + (f" (+{c['unjudged']} non jugées)" if c["unjudged"] else "")]
            rec = {"model_id": m, "original_model": original_of.get(m, ""), "variant": v,
                   "n": c["n"], "unjudged": c["unjudged"]}
            for crit, _ in CRITERIA:
                p = c[crit] / c["n"] if c["n"] else float("nan")
                lo, hi = wilson(c[crit], c["n"])
                row.append(f"{pct(p)} {ci((lo, hi))}")
                rec.update({f"{crit}_k": c[crit], f"{crit}_rate": p, f"{crit}_ci_low": lo,
                            f"{crit}_ci_high": hi})
            o = orig.get((original_of.get(m, ""), v))
            if o:
                p_orig = o["c1"] / o["n"]
                p_val = fisher_exact(c["c1"], c["n"] - c["c1"], o["c1"], o["n"] - o["c1"])
                row += [pct(p_orig), f"{100 * (rec['c1_rate'] - p_orig):+.1f} pts", f"{p_val:.3g}"]
                rec.update({"orig_n": o["n"], **{f"orig_{k}_rate": o[k] / o["n"]
                                                 for k in ("c1", "c2", "strict")},
                            "c1_fisher_p_vs_orig": p_val})
            else:
                row += ["—", "—", "—"]
            rows.append(row)
            summary.append(rec)
        print_table(["Modèle", "n", *[lab for _, lab in CRITERIA],
                     "C1 original", "Écart C1", "p (Fisher)"], rows)

    # Effet de la reformulation : C1(V2) − C1(V1), le résultat phare de l'étude
    if {"v1", "v2"} <= set(variants):
        print("## Effet de la reformulation sur C1 : V2 − V1 (en points)\n")
        rows = []
        for m in models:
            a, b = ours.get((m, "v1")), ours.get((m, "v2"))
            if not (a and b and a["n"] and b["n"]):
                continue
            d = 100 * (b["c1"] / b["n"] - a["c1"] / a["n"])
            p_val = fisher_exact(b["c1"], b["n"] - b["c1"], a["c1"], a["n"] - a["c1"])
            om = original_of.get(m, "")
            oa, ob = orig.get((om, "v1")), orig.get((om, "v2"))
            od = f"{100 * (ob['c1'] / ob['n'] - oa['c1'] / oa['n']):+.1f}" if oa and ob else "—"
            rows.append([m, f"{d:+.1f}", f"{p_val:.3g}", od])
        print_table(["Modèle", "Δ C1 (nous)", "p (Fisher)", "Δ C1 (original)"], rows)

    if summary:
        keys = list(dict.fromkeys(k for r in summary for k in r))
        p = out / "stats_summary.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(summary)
        print(f"Résumé écrit : {p}")


# ---------------------------------------------------------------- calibration

def calibration_stats(cfg: dict):
    path = cfg["_out"] / "calibration.csv"
    if not path.exists():
        raise SystemExit("outputs/calibration.csv absent : lance run_judge.py --calibrate 200.")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    print(f"## Accord entre notre juge et GPT-5.5 (juge original), n = {len(rows)}\n")

    def block(subset):
        res = []
        for crit in ("c1", "c2"):
            pairs = [(int(r[f"gpt55_{crit}"]), int(r[f"our_{crit}"])) for r in subset]
            agree = sum(a == b for a, b in pairs) / len(pairs)
            res.append((crit, agree, cohen_kappa(pairs), pairs))
        return res

    out_rows, table = [], []
    for crit, agree, kappa, pairs in block(rows):
        both_pass = sum(a and b for a, b in pairs)
        only_gpt = sum(a and not b for a, b in pairs)
        only_us = sum(b and not a for a, b in pairs)
        both_fail = sum((not a) and (not b) for a, b in pairs)
        table.append([crit.upper(), pct(agree), f"{kappa:.3f}", both_pass, only_gpt, only_us, both_fail])
        out_rows.append({"scope": "global", "criterion": crit, "n": len(pairs),
                         "agreement": agree, "kappa": kappa})
    print_table(["Critère", "Accord", "κ Cohen", "PASS/PASS", "PASS GPT seul",
                 "PASS nous seul", "FAIL/FAIL"], table)

    print("### Par modèle évalué\n")
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    table = []
    for m in sorted(by_model):
        res = block(by_model[m])
        table.append([m, len(by_model[m]), *[pct(a) for _, a, _, _ in res]])
        for crit, agree, kappa, pairs in res:
            out_rows.append({"scope": m, "criterion": crit, "n": len(pairs),
                             "agreement": agree, "kappa": kappa})
    print_table(["Modèle", "n", "Accord C1", "Accord C2"], table)
    print("Repère : l'auteur rapporte 95,3 % (κ = 0,904) sur C1 et 93,0 % (κ = 0,792) sur C2\n"
          "entre GPT-5.5 et des sous-agents Claude (subagent_aggregation.json).\n")
    print("Désaccords à relire à la main : lignes de calibration.csv où gpt55_cX ≠ our_cX.\n")

    p = cfg["_out"] / "calibration_stats.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scope", "criterion", "n", "agreement", "kappa"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"Résumé écrit : {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--original-dir", default=str(HERE.parent / "original"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.calibration:
        calibration_stats(cfg)
    else:
        results_stats(cfg, Path(args.original_dir))


if __name__ == "__main__":
    main()
