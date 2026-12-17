# Modèle de « consommation attendue » saisonnier (SCRUM-22)

Le détecteur compare la consommation réalisée `y` à une **consommation attendue** `y_hat` ; l'anomalie se lit dans le résidu `y - y_hat` (seuillage : SCRUM-23).
Ce modèle fournit `y_hat` pour chaque pas de 30 min (pas de modélisation retenu par l'équipe, voir Q1 dans le wiki), **strictement hors échantillon** : il ne voit jamais le jour qu'il prédit.

Code : [`src/anomalies_elec/models/expected_consumption.py`](../src/anomalies_elec/models/expected_consumption.py) · Tests : [`tests/test_expected_consumption.py`](../tests/test_expected_consumption.py) · Paramètres : section `expected_model` de [`configs/default.yaml`](../configs/default.yaml).

## 1. Commandes

```bash
# Prérequis : couche traitée data/processed/level=national (features.preprocess)

# Entraîner sur les 3 dernières années disponibles -> data/models/expected_consumption.json
uv run python -m anomalies_elec.models.expected_consumption

# Entraîner jusqu'à une date (exclue)
uv run python -m anomalies_elec.models.expected_consumption --train-end 2024-12-31

# Évaluation hors échantillon : entraînement sur les 3 ans qui précèdent START, test sur [START, END], comparaison à RTE
uv run python -m anomalies_elec.models.expected_consumption --backtest 2025-01-01 2025-12-31
```

Dans le code, le modèle a la même interface que les baselines (`compute_residuals(df)`) et il est disponible dans `evaluate_detector(df, detector_type="expected_model")`, donc dans le script d'évaluation SCRUM-27. Il charge l'artefact entraîné au préalable.

## 2. Pourquoi une régression plutôt que MSTL

Essais sur la vague de froid de février 2012, prévision de chaque jour à partir des 56 jours précédents (hors échantillon) :

| Consommation attendue | MAE (MW) |
| :--- | ---: |
| MSTL + AutoETS (sans météo) | 1 800 |
| MSTL + AutoARIMA (sans météo, témoin) | 1 862 |
| MSTL + AutoARIMA + HDD | 1 713 |
| Prévision RTE J | 514 |

- Dans `statsforecast`, la température n'agit que sur la **tendance** : elle déplace le niveau mais ne déforme pas la courbe journalière (le froid pèse surtout sur la pointe du soir).
- Les erreurs restantes suivaient le **jour de la semaine** (dimanches trop bas, lundis trop hauts) : 8 semaines d'historique ne suffisent pas à séparer cycle hebdomadaire et effet météo.
- Les résidus MSTL de `features/residuals.py` sont **dans l'échantillon** (le point prédit sert à l'ajustement) : ils absorbent une partie des anomalies et ne conviennent pas à la détection en continu.

Une régression additive (même principe que Prophet, autorisé par le ticket) sur 3 ans règle ces trois points et s'entraîne en quelques secondes.

## 3. Formulation

```
y_hat = profil (pas horaire local x type de jour)     5 types : lundi, mardi-jeudi, vendredi, samedi, dimanche/férié
      + pas horaire x HDD + pas horaire x CDD         HDD/CDD sur la température lissée 24 h (seuils 15,1 / 21,7 °C)
      + Fourier annuel (ordre 1 par pas horaire,      durée du jour : l'heure de la pointe du soir bouge avec la saison
        ordres 2-3 globaux)
      + jour férié, pont
      + vacances scolaires x type de jour             en août la baisse touche les jours ouvrés, pas le dimanche
      + correction de niveau                          médiane des résidus journaliers des 7 jours précédents
```

- **Ajustement** : moindres carrés ridge (`ridge_alpha = 1`), sur les points `quality_flag == "OK"` avec météo, fenêtre glissante de `train_years = 3` ans. **Le niveau moyen n'est pas pénalisé** (données centrées) : sinon la pénalité rétrécit le profil (~60 GW) et biaise toute la prévision vers le bas (-11 % de MAE sur 2025 une fois corrigé).
- **Correction de niveau** : suit les dérives lentes que le calendrier et la météo n'expliquent pas (ex. sobriété après 2022). Strictement causale : le jour J n'utilise que J-7 … J-1 (testé). La **médiane** empêche qu'une seule journée anormale déplace les jours suivants. Une correction sur la seule veille réduit encore la MAE (1 156 MW sur 2025), mais une anomalie de la veille créerait une « anomalie fantôme » le lendemain et le modèle absorberait en un jour une anomalie qui dure : à éviter pour un détecteur. `level_correction_days = 0` la désactive.
- **Garde-fous** : avertissement `InSampleWarning` si la période prédite recouvre la fenêtre d'entraînement, `ShortTrainingWarning` si l'entraînement couvre moins d'un an (la composante annuelle extrapole mal). Sans météo, `y_hat` vaut `NaN`.
- **Artefact** : JSON lisible (`data/models/expected_consumption.json`, ignoré par Git) avec paramètres, fenêtre d'entraînement, ordonnée à l'origine et coefficients. Le passage au registre MLflow est prévu dans SCRUM-25.

## 4. Validation hors échantillon

Backtests (`--backtest`), entraînement sur les 3 ans qui précèdent la période, données du 2026-12-17 :

| Période de test | MAE modèle | Biais modèle | MAE sans correction de niveau | MAE RTE J | Biais RTE J |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Froid, 2017-01-09 → 02-05 | 1 173 | -248 | 2 096 | 547 | +185 |
| Août, 2025-07-28 → 08-24 | 1 053 | -2 | 1 143 | 1 041 | +916 |
| Année 2024 | 1 383 | -51 | 1 685 | 1 250 | +1 168 |
| Année 2025 | 1 313 | +41 | 1 359 | 1 159 | +1 030 |

La prévision RTE reste plus précise (elle utilise des prévisions météo et des modèles opérationnels), mais elle est **biaisée d'environ +1 GW depuis 2024** ; le modèle ne l'est pas.

**Vague de froid de janvier 2017** (critère d'acceptation) : pendant l'épisode (17-26 janvier, MAE 1 118 MW contre 567 pour RTE), le résidu reste centré sur 0 (moyenne journalière entre -1,2 et +1,1 GW) : **pas d'alerte continue sur toute la vague de froid**, comme le demande le sujet.

![Vague de froid 2017](assets/expected_model/vague_froid_2017.png)

**Dimanches calmes d'août 2025** (critère d'acceptation) : MAE de 1 209 MW sur les dimanches (RTE : 1 134) et 1 027 sur les autres jours (RTE : 1 026). Le 15 août (vendredi férié) reste sous-estimé jusqu'à +5 GW : voir limites.

![Dimanches d'août 2025](assets/expected_model/dimanches_ete_2025.png)

## 5. Limites et suites

- **Météo en temps réel** : l'entraînement et les backtests utilisent la température observée. En service, il faudra une **prévision** de température (questions ouvertes Q2 et Q7, ingestion météo SCRUM-16, P1).
- **Historique pour `/detect`** : la correction de niveau du jour J utilise les résidus de J-7 … J-1. Sans historique, elle vaut 0 (pas de `NaN`, mais `y_hat` perd la correction et devient moins précis). `compute_residuals(df, history=...)` accepte cet historique : l'API doit envoyer au moins 8 jours avant la période à analyser (question ouverte Q7, P4, SCRUM-18 ; même besoin que J-7, voir C11).
- **Jours fériés d'été** : un férié est traité comme un dimanche ; en août l'écart férié/ouvré est plus faible et le 15 août est sous-estimé (+3 à +5 GW). À surveiller au seuillage (SCRUM-23), ou à corriger avec un type de jour « férié d'été ».
- **Froid extrême** : sans la correction de niveau, le modèle sous-estime la vague de froid de 2017 (biais +2 GW) : la réponse au froid n'est pas tout à fait linéaire en HDD.
- **Pic du 08/02/2012 (~102 GW)** : il est prévisible une fois la météo prise en compte (écart à RTE ≈ -0,6 GW). L'`expected_alert: true` de `cold_wave_feb_2012` dans `configs/reference_events.yaml` pénaliserait un détecteur qui tient compte de la météo : question ouverte Q6, à trancher avant l'évaluation SCRUM-27.
- **Pas de 15 min** : le ticket parle de « chaque quart d'heure » ; le modèle suit `project.freq` (30 min, décision d'équipe) et fonctionnerait au pas de 15 min si la couche traitée l'était.
- **Suite** : seuillage dynamique sur ces résidus (SCRUM-23), suivi MLflow et registre (SCRUM-25 / SCRUM-39), choix des paramètres de correction de niveau avec les anomalies synthétiques de SCRUM-27.
