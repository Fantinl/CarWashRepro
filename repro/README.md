# Reproduction du test du lave-auto

Reproduction de Acher (2026), https://github.com/acherm/laveauto-llm (clone dans `../original`).
Python 3.11 ou plus récent, aucune dépendance à installer.

## Utilisation

1. **Configurer** `config.toml` : clés API, modèles (`enabled = true`), limites de requêtes.
2. **Petit test** (2 réponses par modèle) :
   `python3 run_generation.py --n 1 && python3 run_judge.py && python3 stats.py`
   Ensuite, supprime `outputs/` avant la vraie expérience.
3. **Calibrer le juge** sur les réponses originales déjà jugées par GPT-5.5 :
   `python3 run_judge.py --calibrate 208 && python3 stats.py --calibration`
4. **Générer** les réponses : `python3 run_generation.py` (120 × 2 formulations par modèle).
5. **Juger** et produire le CSV : `python3 run_judge.py`, qui écrit `outputs/results.csv`.
6. **Calculer les chiffres** : `python3 stats.py`, qui écrit `outputs/stats_summary.csv`.

Chaque script peut être relancé à tout moment : il reprend là où il s'est arrêté
(quota atteint, Ctrl+C...).

## Fichiers de sortie (`outputs/`)

| Fichier | Contenu |
|---|---|
| `generations.jsonl` | Réponses brutes avec le modèle renvoyé par l'API, les tokens, l'horodatage |
| `judgments.jsonl` | Verdicts bruts du juge |
| `results.csv` | Une ligne par réponse : réponse, C1, C2, strict, justifications du juge |
| `stats_summary.csv` | Taux par modèle × formulation, IC 95 %, comparaison avec l'original |
| `calibration.csv` / `calibration_stats.csv` | Comparaison de notre juge avec GPT-5.5 |
| `runs_meta.jsonl` | Trace des exécutions : hash du config, versions de Python et du CLI claude |

## Écarts au protocole original (à documenter)

- **Juge :** Claude Opus 5.5 au lieu de GPT-5.5, avec le même prompt, copié tel quel.
  Il est validé par la calibration.
- **Modèles Claude appelés via le CLI `claude -p` (abonnement) :** la température ne peut pas
  être réglée (on reste à la valeur par défaut au lieu de 0.7), et le CLI ajoute un petit
  contexte (environ 690 tokens d'entrée pour une question d'environ 30 tokens).
- **Autres modèles :** fournisseurs différents d'OpenRouter, donc la quantification et le
  déploiement peuvent différer pour un même nom de modèle.
