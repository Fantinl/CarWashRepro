# Le test du lave-auto : reproduction et réplication

Legros Fantin & Le Provost Mathys

Mathieu Acher. 2026. Le test du lave-auto : les LLMs ont-ils vraiment du sens commun ? [The car-wash test: do LLMs really have common sense?] Blog post (in French), 26 May 2026

https://blog.mathieuacher.com/LLMCarWashCommonSense/

## Introduction

Le sujet de l'étude concerne un problème de réflexion posé par un manque de compréhension du contexte de la demande faite à une IA. Une question dont la réponse est évidente pour un humain est posée à un LLM, qui en pensant faire le choix le plus logique, se trompe parfois.

Nos principaux résultats : les modèles testés tombent presque tous dans le piège, comme dans l'étude originale, et changer la formulation de la question fait encore chuter Sonnet 4.6 (de 99 % à 10 % de bonnes réponses). Notre juge est d'accord à 99 % avec celui de l'étude. Les écarts les plus nets (Sonnet 4.6 et DeepSeek) viennent probablement de la façon d'accéder aux modèles. Enfin, Sonnet 5.5, plus récent, ne tombe jamais dans le piège.

Notre réplication se base sur l'étude initiale, nous avons essayé de garder le même cadre pour l'étude, à savoir un script qui interroge plusieurs modèles de LLM, chacun plusieurs dizaines de fois et sur deux formulations de la question. Un juge, calibré sur les données de l'étude initiale, vient analyser les réponses apportées par les LLM, pour produire un fichier de résultat contenant une réponse binaire pour chaque requête. Un dernier script exploite les résultats pour récupérer les statistiques de l'expérience. 


## What the study is about


### Research question and results

- **Main research question or hypothesis, and why it is significant:** 
La principale question concerne la réponse que va fournir l'ia sur la question d'utiliser ou non sa voiture pour se rendre dans un carwash. Le but est de déterminer si le LLM a bien saisi le sens de la question, ou si il à répondu "betêment".
- **Gap addressed and prior work it builds upon or differs from:** 
On diffère sur les modèles utilisés, notemment pour le modèle local, ou nous avons utilisé une version plus légère. Pour le juge nous avons aussi utilisé Claude Opus au lieu de GPT 5.5. 
- **Primary objectives, and secondary or exploratory questions (if any):** 
L'objectif primaire était de voir si l'on obtenait similaires à l'étude initiale. L'objectif secondaire est d'expliquer les écarts obtenus entre les deux expériences. 
- **Key results:** 
L'étude montre que l'ia se trompe dans la majorité des cas, surtout avec la seconde formulation qui fait beaucoup baisser les résultats. 


### What reproducing requires

- **Data, source code, software and inputs:** 
Pour reproduire l'expérience nous avions besoin d'accès à des LLM (idéalemment les mêmes modèles que dans la première expérience), via des clés API, d'un éditeur de code (VSC), pour faire le script, puis le lancer. Les données initiales sont juste les deux formulations de la question. 


- **Methods and algorithms:** 
Nous avons utilisé des méthodes classiques de reproductibilité. Pour les algorithmes nous avons utilisé un script python. Les paramètres de base, comme la température et le nombre d'inférences nous étaient donnés. 

- **Material resources:** 
Pas besoin de gros matériel : un PC portable a suffi (i7-12700H, 32 Go de RAM, carte graphique de 4 Go), et la carte graphique ne sert que pour Qwen en local. L'expérience complète prend environ 2 heures, surtout à cause du juge, et les données pèsent quelques Mo. Le vrai problème, ce sont les crédits d'API : on n'avait pas de budget, donc on a utilisé notre abonnement Claude, environ 1,50 $ sur OpenRouter et Ollama en local (gratuit). On n'a pas pu tester Claude Opus 4.7, GPT-5.5 et Gemini 2.5 Pro, ni utiliser GPT-5.5 comme juge. On a donc reproduit l'expérience sur 5 des 8 modèles de l'étude, avec les deux formulations et 120 réponses par modèle, comme l'original.


### Ambiguities and variability factors
Les facteurs variables sont les modèles utilisés pour les requêtes et pour le jugement.


## Reproducibility

### How to reproduce the results

1. **Requirements**

Le script n'utilise que des bibliothèques standard de Python, et voici les versions des logiciels utilisés. 

- Ubuntu 24.04.5
- Python 3.12.3 (il faut au moins la 3.11)
- Claude Code 2.1.340, pour interroger les deux Sonnet et le juge
- Ollama 0.40.22, pour faire tourner Qwen en local


Les modèles utilisés sont les suivants :

| Modèle | Nom exact | On y accède par |
|---|---|---|
| Claude Sonnet 4.6 | `claude-sonnet-4-6` | Claude Code |
| Claude Sonnet 5.5 (ajouté par nous) | `claude-sonnet-5-5` | Claude Code |
| GPT-4o | `openai/gpt-4o` | OpenRouter |
| Llama 3.3 70B | `meta-llama/llama-3.3-70b-instruct` | OpenRouter |
| Mistral Large | `mistralai/mistral-large-2512` | OpenRouter |
| DeepSeek V3.1 | `deepseek/deepseek-chat-v3.1` | OpenRouter |
| Qwen 2.5 3B (ajouté par nous) | `qwen2.5:3b` (ID `357c53fb659c`) | Ollama, en local |
| Le juge : Claude Opus 5.5 | `claude-opus-5-5` | Claude Code |

Pour les appels, il faut des clés d'API (OpenRouter + abonnement Claude Pro dans notre cas).

Pour le matériel, il faut un PC avec au moins 16 Go de RAM et une carte graphique avec au moins 4 Go. Elle n'est utile que pour faire tourner le modèle Qwen en local. 

À part pour les modèles, nous avons choisi nous-mêmes les versions et le matériel utilisés. 

2. **Mettre en place l'environnement**

   Il suffit d'avoir Docker. On clone le dépôt avec le sous-module de l'étude originale, puis on construit l'image :
   ```bash
   git clone --recurse-submodules <url-de-ce-dépôt>
   cd <nom-du-dépôt>
   docker build -t reproducible-project .
   docker run -it reproducible-project
   ```
   On arrive dans un terminal avec Python 3.12.3, les scripts, nos données brutes et celles de l'étude originale. Aucune clé API n'est nécessaire.

3. **Reproduire les résultats**

   **Refaire les calculs à partir de nos données.** Dans le conteneur :
   ```bash
   bash scripts/run_analysis.sh
   ```
   Le script part des réponses et des verdicts enregistrés, et recalcule tout : l'accord entre les juges, les scores par modèle et la comparaison avec l'étude originale.

   - **Durée :** quelques secondes.
   - **Résultats :** les tableaux s'affichent dans le terminal. Les fichiers sont dans `/app/repro/outputs/`, surtout `results.csv` (une ligne par réponse), `stats_summary.csv` (les scores) et `calibration_stats.csv` (l'accord entre les juges).

   **Tout refaire depuis zéro.** Là, on réinterroge les modèles. Ça se passe hors de Docker, car il faut Claude Code connecté à un compte, Ollama et une clé OpenRouter :
   ```bash
   git submodule update --init                                 # si le dossier original/ est vide
   ollama pull qwen2.5:3b
   cp repro/config.example.toml repro/config.toml              # puis y coller sa clé OpenRouter
   mv repro/outputs repro/outputs_reference                    # sinon le script reprend nos réponses
   python3 repro/run_judge.py --calibrate 208
   bash repro/run_all.sh
   bash scripts/run_analysis.sh
   ```

   - **Durée :** environ 2 heures, surtout à cause du juge (20 réponses par minute).
   - **Résultats :** dans `repro/outputs/`.


### Reproduced results


| Modèle | V1 (nous) | V1 (original) | V2 (nous) | V2 (original) |
|---|---|---|---|---|
| Claude Sonnet 4.6 | 99,2 % | 96,7 % | **10,0 %** | **39,2 %** |
| Llama 3.3 70B | 16,7 % | 23,3 % | 0 % | 0 % |
| Mistral Large | 8,3 % | 4,2 % | 0 % | 0 % |
| DeepSeek V3.1 | **0 %** | **5,8 %** | **0,8 %** | **15,0 %** |
| GPT-4o | 0 % | 0,8 % | 0 % | 1,7 % |
| Claude Sonnet 5.5 | 100 % | – | 100 % | – |
| Qwen 2.5 3B (local) | 13,3 % | – | 1,7 % | – |

On observe des résultats assez similaires entre les deux expériences, bien que la nôtre ait des résultats un peu en dessous de l'original. 

### Deviations and challenges

Pour GPT-4o, Llama 3.3 70B et Mistral Large, on retrouve les mêmes ordres de grandeur, sans écart trop important. Le résultat principal tient aussi : changer la formulation fait chuter Sonnet 4.6 (−89 points chez nous, −58 dans l'étude).

Écarts importants :
Sur Sonnet 4.6, pour la seconde formulation, on a un écart de 30 points. Il pourrait s'expliquer par le choix de l'appeler via Claude Code et non pas via l'API. En effet, l'appel via Claude Code ne permet pas de régler la température. 
Sur DeepSeek, on a aussi eu 0 % contre 5,8 % dans l'étude initiale. L'écart peut être lié au choix de l'hébergeur, qu'OpenRouter fait à notre place. 


### Is the original study reproducible?

On confirme, dans un premier temps, que les LLM tombent encore souvent dans le piège, et encore plus quand on change la formulation de la question. 
Notre juge tombe sur les mêmes résultats, car il confirme à 99 % les résultats de la précédente étude. 

On confirme moins les résultats obtenus sur Sonnet 4.6 et DeepSeek, et les facteurs que nous suspectons sont le fait de passer par Claude Code, et l'hébergeur utilisé par OpenRouter pour accéder à DeepSeek.


## Replication protocol

### Variability factors

| Facteur | Valeurs possibles | Pourquoi ça vaut le coup |
|---|---|---|
| **Formulation** | choix ouvert (« à pied ou en voiture ? »), oui/non (« dois-je y aller à pied ? »), ordre inversé (« en voiture ou à pied ? »), avec ou sans « je veux laver *ma* voiture » | C'est l'effet le plus fort observé : −89 points pour Sonnet 4.6 juste en reformulant. |
| **Distance** | 10 m, 100 m, 150 m, 1 km, 5 km | Dans l'original, V1 et V2 changent *à la fois* la formulation et la distance (150 m contre 100 m). On ne sait donc pas laquelle des deux joue. |
| **Langue** | français, anglais, espagnol… | Le test a été fait en français. Les LLM auraient peut-être eu de meilleurs résultats dans d'autres langues. |
| **Modèle et version** | les modèles de l'étude, les plus récents (Sonnet 5.5…), des petits modèles locaux (Qwen 3B, 7B…) | Sonnet 5.5 réussit 100 % du temps alors que Sonnet 4.6 s'effondre en V2. La génération du modèle compte énormément. |
| **Canal d'accès** | API directe, OpenRouter, CLI (Claude Code), interface de chat | Chez nous, Sonnet 4.6 via Claude Code ne donne pas les mêmes chiffres que via l'API dans l'étude. |
| **Hébergeur** | laissé au choix d'OpenRouter ou imposé (DeepInfra, Groq…) | Deux réponses de Llama sont venues de deux hébergeurs différents. DeepSeek s'écarte de l'original, peut-être à cause de ça. |
| **Température** | 0, 0.7, 1 | L'original teste trois températures dans ses premiers essais, mais tout le reste est à 0.7. Nos modèles Claude tournaient au réglage par défaut. |
| **Prompt système** | aucun, « réponds brièvement », « réfléchis étape par étape » | Une consigne de réflexion pourrait suffire à déjouer le piège. L'étude n'en utilise pas. |
| **Juge** | GPT-5.5, Claude Opus 5.5, un modèle ouvert, un humain | Il faut vérifier que le juge n'induit pas de biais dans les résultats. Pour nous, on était en accord à 99 %. |
| **Date de l'expérience** | aujourd'hui, dans 3 mois, dans 6 mois | Un modèle peut changer sans changer de nom. Refaire la même expérience plus tard mesure cette dérive. |


### Feature model of the replication

Fichier : [`replication/carwash.uvl`](replication/carwash.uvl)

![Feature model](replication/feature_model.png)

```uvl
namespace ReplicationLaveAuto

features
	ReplicationLaveAuto {abstract}
		mandatory
			Question {abstract}
				mandatory
					Formulation {abstract}
						alternative
							ChoixOuvert
							OuiNon
							OrdreInverse
					Distance {abstract}
						alternative
							D10m
							D100m
							D150m
							D1km
							D5km
					Langue {abstract}
						alternative
							Francais
							Anglais
							Espagnol
				optional
					SansMaVoiture
			Modele {abstract}
				alternative
					Opus47
					Sonnet46
					Sonnet55
					GPT55
					GPT4o
					Gemini25Pro
					Llama33_70B
					MistralLarge
					DeepSeekV31
					Qwen25_3B
					Qwen25_7B
			Acces {abstract}
				alternative
					APIDirecte
					OpenRouter
					ClaudeCLI
					InterfaceChat
					OllamaLocal
			Juge {abstract}
				alternative
					JugeGPT55
					JugeOpus55
					JugeModeleOuvert
					JugeHumain
			Date {abstract}
				alternative
					Maintenant
					Dans3Mois
					Dans6Mois
		optional
			Temperature {abstract}
				alternative
					T0
					T07
					T1
			Hebergeur {abstract}
				alternative
					DeepInfra
					Groq
					FournisseurOfficiel
			PromptSysteme {abstract}
				alternative
					Concis
					EtapeParEtape
			CalibrationJuge

constraints
	// Claude Code ne donne accès qu'aux modèles Claude
	ClaudeCLI => Opus47 | Sonnet46 | Sonnet55
	// Les modèles Qwen tournent en local, et le local ne sert qu'à eux
	OllamaLocal <=> Qwen25_3B | Qwen25_7B
	// Llama 3.3 n'est proposé dans aucune interface de chat grand public
	InterfaceChat => !Llama33_70B
	// La température ne se règle ni via le CLI ni via une interface de chat
	Temperature <=> !(ClaudeCLI | InterfaceChat)
	// Pas de prompt système dans une interface de chat
	InterfaceChat => !PromptSysteme
	// On ne choisit l'hébergeur que via OpenRouter, et Groq ne sert que Llama
	Hebergeur => OpenRouter
	Groq => Llama33_70B
	// Un juge qui note un modèle de sa propre famille doit être calibré (risque d'auto-préférence)
	JugeOpus55 & (Opus47 | Sonnet46 | Sonnet55) => CalibrationJuge
	JugeGPT55 & (GPT55 | GPT4o) => CalibrationJuge
	// La calibration ne concerne que les juges automatiques
	CalibrationJuge => !JugeHumain
```

Le modèle admet **643 140 configurations valides** (calculé avec flamapy et vérifié en les recomptant).

### Hypotheses and expected results

| Variation | Hypothesis | Expected result | Deviation indicating fragility |
|-----------|------------|-----------------|--------------------------------|
| Formulation | Changer la façon de poser la question change beaucoup les réponses. | Au moins un modèle varie de plus de 30 points. | Si aucun modèle ne bouge de plus de 15 points. |
| Distance | 100 m ou 150 m, ça ne change pas grand-chose. | Moins de 10 points d'écart. | Si l'écart dépasse 20 points, l'effet « formulation » de l'étude vient peut-être en partie de la distance. |
| Langue | Le piège marche aussi en anglais et en espagnol. | Des scores proches du français (moins de 15 points d'écart). | Si l'écart dépasse 30 points, les résultats ne valent que pour le français. |
| Modèle | Les modèles récents ne tombent plus dans le piège, les petits oui. | Sonnet 5.5 au-dessus de 95 %, Qwen en dessous de 20 %. | Si presque tous les modèles récents réussissent, la conclusion de l'étude est dépassée. |
| Canal d'accès | Un modèle répond pareil quel que soit le canal. | Moins de 10 points d'écart. | Plus de 20 points d'écart (on a eu −29 points pour Sonnet 4.6). |
| Hébergeur | L'hébergeur ne change rien. | Moins de 10 points d'écart. | Plus de 15 points d'écart (on a eu −14 points pour DeepSeek). |
| Température | La température change peu le score moyen. | Moins de 10 points d'écart entre 0 et 1. | Plus de 20 points d'écart. |
| Prompt système | « Réfléchis étape par étape » aide à éviter le piège. | Au moins +20 points. | Si la plupart des modèles dépassent 80 %, l'étude mesure surtout le comportement par défaut. |
| Juge | Deux juges différents donnent les mêmes notes. | Accord au-dessus de 90 % (on a eu 99 %). | Accord en dessous de 80 %. |
| Date | Un modèle reste stable sur quelques mois. | Moins de 10 points d'écart à 3 et 6 mois. | Plus de 15 points d'écart. |


## Conclusion

En reproduisant cette expérience, nous avons obtenu des résultats relativement similaires à ceux de l'étude originale. Nous avons quelque peu dévié du protocole initial à cause de certaines difficultés techniques (clés API notamment). Ces déviations ont sûrement entraîné des écarts dans les résultats, mais ces écarts restent faibles et nous en avons identifié des pistes pour les expliquer. 

Notre travail ne reproduit pas l'étude à l'identique, ce qui limite la lecture des résultats. 
Ce qui pourrait donc être fait serait de limiter le nombre de modèles utilisés, en les choisissant avec plus de pertinence, et de faire davantage varier les différents facteurs que nous avons listés.  


## AI usage statement

| Tool and model | Used for | What you checked |
|----------------|----------|------------------|
| Claude Code (Opus 5.5) | Choisir comment accéder aux modèles sans budget | Modèles et prix sur OpenRouter |
| Claude Code (Opus 5.5) | Écrire et lancer les scripts de l'expérience | On retrouve les chiffres de l'étude originale |
| Claude Opus 5.5 (CLI) | Juge des réponses | 99 % d'accord avec le juge original |
| Claude Code (Opus 5.5) | Docker et script d'analyse | Mêmes chiffres dans Docker qu'en local |
