#!/usr/bin/env python3
"""Étape 1 : interroger les modèles (2 formulations × n_runs réponses par modèle).

Les réponses sont ajoutées au fur et à mesure dans outputs/generations.jsonl.
Relancer le script reprend là où il s'est arrêté (quota atteint, Ctrl+C...).

Exemples :
  python3 run_generation.py                         # tous les modèles activés
  python3 run_generation.py --models llama-3.3-70b  # un seul modèle
  python3 run_generation.py --n 2                   # petit test : 2 réponses par cellule
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import (HERE, JsonlWriter, QuotaExhausted, RateLimiter, call_model,
                    claude_cli_version, load_config, now_iso, read_jsonl)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.toml"))
    ap.add_argument("--models", nargs="*", help="ids de modèles (défaut : ceux avec enabled = true)")
    ap.add_argument("--variants", nargs="*", help="formulations (défaut : toutes)")
    ap.add_argument("--n", type=int, help="nombre de réponses par cellule (défaut : n_runs du config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    exp = cfg["experiment"]
    n_runs = args.n or exp["n_runs"]
    temperature = exp.get("temperature")
    variants = args.variants or list(cfg["variants"])
    models = [m for m in cfg["models"]
              if (m["id"] in args.models if args.models else m.get("enabled", True))]
    if not models:
        sys.exit("Aucun modèle sélectionné (vérifie enabled = true dans config.toml).")

    out = cfg["_out"]
    gen_path = out / "generations.jsonl"
    done = {r["gen_id"] for r in read_jsonl(gen_path)}
    writer = JsonlWriter(gen_path)
    errors = JsonlWriter(out / "generation_errors.jsonl")

    # Trace de l'exécution (pour le rapport de reproductibilité)
    cfg_bytes = open(cfg["_path"], "rb").read()
    JsonlWriter(out / "runs_meta.jsonl").write({
        "step": "generation", "started": now_iso(),
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
        "claude_cli": claude_cli_version(cfg["providers"].get("claude", {}))
        if any(cfg["providers"][m["provider"]]["type"] == "claude_cli" for m in models) else None,
        "models": [m["id"] for m in models], "variants": variants, "n_runs": n_runs,
    })

    limiters = {name: RateLimiter(p.get("requests_per_minute", 60), p.get("concurrency", 1))
                for name, p in cfg["providers"].items()}
    stopped = set()          # fournisseurs dont le quota est épuisé
    stop_lock = threading.Lock()

    tasks = []
    for m in models:
        for v in variants:
            for i in range(n_runs):
                gid = f"{m['id']}|{v}|{i}"
                if gid not in done:
                    tasks.append((m, v, i, gid))

    total = len(models) * len(variants) * n_runs
    print(f"{total - len(tasks)}/{total} réponses déjà présentes, {len(tasks)} à générer.")
    if not tasks:
        return

    def run(task):
        m, v, i, gid = task
        prov_name = m["provider"]
        if prov_name in stopped:
            return "skipped"
        prov_type = cfg["providers"][prov_name]["type"]
        with limiters[prov_name]:
            if prov_name in stopped:
                return "skipped"
            t0 = time.monotonic()
            try:
                r = call_model(cfg, prov_name, m["model"], cfg["variants"][v]["question"],
                               system_prompt=None,  # comme l'original : pas de prompt système
                               temperature=None if prov_type == "claude_cli" else temperature)
            except QuotaExhausted as e:
                with stop_lock:
                    if prov_name not in stopped:
                        stopped.add(prov_name)
                        print(f"\n[{prov_name}] QUOTA ÉPUISÉ, arrêt de ce fournisseur : {e}\n")
                return "skipped"
            except Exception as e:  # noqa: BLE001
                errors.write({"gen_id": gid, "time": now_iso(), "error": str(e)})
                return "error"
        writer.write({
            "gen_id": gid, "model_id": m["id"], "provider": prov_name,
            "api_model": m["model"], "original_model": m.get("original", ""),
            "variant": v, "run_index": i, "question": cfg["variants"][v]["question"],
            "temperature": None if prov_type == "claude_cli" else temperature,
            "timestamp": now_iso(), "latency_s": round(time.monotonic() - t0, 2), **r,
        })
        return "ok"

    counts = {"ok": 0, "error": 0, "skipped": 0}
    # Un pool de threads par fournisseur : ils avancent en parallèle sans se bloquer.
    executors = {p: ThreadPoolExecutor(max_workers=cfg["providers"][p].get("concurrency", 1))
                 for p in {m["provider"] for m in models}}
    try:
        futs = [executors[t[0]["provider"]].submit(run, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            counts[f.result()] += 1
            if k % 10 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}  ok={counts['ok']} erreurs={counts['error']} "
                      f"sautées={counts['skipped']}", flush=True)
    except KeyboardInterrupt:
        for ex in executors.values():
            ex.shutdown(wait=False, cancel_futures=True)
        print("\nInterrompu : les réponses déjà obtenues sont sauvegardées. Relance pour reprendre.")
        raise SystemExit(1)
    for ex in executors.values():
        ex.shutdown()

    print(f"\nTerminé : {counts}. Fichier : {gen_path}")
    if counts["error"]:
        print(f"Détail des erreurs : {out / 'generation_errors.jsonl'} (relance pour réessayer)")
    if stopped:
        print(f"Quota épuisé pour : {', '.join(sorted(stopped))}. Relance plus tard pour compléter.")


if __name__ == "__main__":
    main()
