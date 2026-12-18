#!/usr/bin/env bash
# Recalcule tous les chiffres à partir des réponses et verdicts déjà enregistrés.
# Aucun appel à un modèle : ni clé API, ni internet.
set -euo pipefail
cd "$(dirname "$0")/../repro"

CONFIG=config.toml
[ -f "$CONFIG" ] || CONFIG=config.example.toml

python3 run_judge.py --config "$CONFIG" --export-only
python3 stats.py --config "$CONFIG" --calibration
python3 stats.py --config "$CONFIG"
