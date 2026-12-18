#!/bin/bash
# Expérience complète : génération, jugement, statistiques. Relançable à tout moment.
cd "$(dirname "$0")" || exit 1
python3 run_generation.py > outputs_generation.log 2>&1 &
GEN=$!
# Juge pendant ce temps les réponses déjà présentes, puis les nouvelles
python3 run_judge.py > outputs_jugement.log 2>&1
wait $GEN
python3 run_judge.py >> outputs_jugement.log 2>&1
python3 stats.py > outputs_stats.log 2>&1
