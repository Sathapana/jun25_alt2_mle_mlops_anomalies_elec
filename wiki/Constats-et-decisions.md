# Constats et décisions

Page de référence pour **ce qu'on a appris sur les données**, **ce qu'on a décidé** et **ce qui reste ouvert**. Ajouter une ligne par PR (voir [Conventions d'équipe](Conventions-equipe)) ; la décision est aussi notée en commentaire `**Décision :**` dans le ticket Jira concerné.

## Constats sur les données

| # | Constat | Impact | Source |
| :--- | :--- | :--- | :--- |
| C1 | Historique consolidé : `consommation` et production au **pas de 30 min** (:15 et :45 toujours vides), prévisions RTE à 15 min | Série de 48 points/jour ; `mstl_season_lengths: [96, 672]` et `weekly_lag_steps: 672` supposent 15 min | SCRUM-13 |
| C2 | Flux temps réel : `consommation` au **pas de 15 min** | Pas différent de l'historique : choix du pas de modélisation à faire (Q1) | SCRUM-45 |
| C3 | Passage à l'heure d'été : **60 lignes fantômes** (heures locales inexistantes 02:xx) | Supprimées au backfill | SCRUM-13 |
| C4 | Passage à l'heure d'hiver : **1 h manquante** chaque année (14 trous 2012–2025, + 2026-10-25 en TR) | Non comblé en couche brute ; `MISSING_GAP` en couche traitée | SCRUM-13, SCRUM-45 |
| C5 | Valeurs texte `"ND"` dans `gaz_cogen` et `ech_comm_allemagne_belgique` | Convertir en `NaN` en couche traitée | SCRUM-13 |
| C6 | Une seule mesure manquante : `consommation` au 2026-01-01 00:00 (Paris) | Négligeable | SCRUM-13 |
| C7 | Historique consolidé arrêté au **2026-08-31** ; 2026 encore « consolidé », pas « définitif » | Relancer le backfill à la publication des définitives | SCRUM-13 |
| C8 | Le jeu temps réel est une **fenêtre glissante** (les lignes disparaissent à la publication du consolidé) | Archiver nous-mêmes chaque réponse API (audit M+1) | SCRUM-45 |
| C9 | Le TR contient les lignes futures de la journée (prévisions seules, consommation vide) et est publié avec ~20 min de retard | Points non publiés écartés ; fenêtre de recouvrement de 6 h | SCRUM-45 |
| C10 | Open-Meteo Archive est horaire | Interpolation linéaire sur 15 min (évite des marches dans les résidus) | SCRUM-21 |
| C11 | Les baselines ne comblent plus une valeur attendue manquante par la valeur réalisée : J-7 → résidu `NaN` pendant les 7 premiers jours, RTE → `NaN` si la prévision J et J-1 manque ou est invalide | Pas de fuite, mais `/detect` (Step 13) ne produit aucune alerte J-7 sur une requête de quelques heures sans historique : prévoir l'historique côté API (P4, SCRUM-18 / Step 13, voir Q7) | SCRUM-17 |
| C12 | En août, la baisse de consommation touche les jours ouvrés, pas le dimanche ; le 15 août reste sous-estimé de +3 à +5 GW par un profil « dimanche » | Vacances scolaires croisées avec le type de jour dans le modèle de consommation attendue | SCRUM-22 |
| C13 | La prévision RTE J est biaisée d'environ +1 GW depuis 2024 (réalisé > prévu) | Comparer les détecteurs sur la MAE et le biais, pas seulement la MAE | SCRUM-22 |

## Journal des décisions

| Date | Décision | Raison | Ticket |
| :--- | :--- | :--- | :--- |
| 2026-11-25 | Stack : **Airflow**, **PostgreSQL**, **Grafana** (MLflow et FastAPI imposés) | Airflow enseigné et répandu ; PostgreSQL gère la concurrence API/workers/dashboard ; Grafana branché sur PostgreSQL | SCRUM-10 |
| 2026-11-26 | Tous les horodatages en **UTC** (`ds`) | Lags saisonniers fixes cassés par les changements d'heure en heure locale | SCRUM-13 |
| 2026-11-26 | Backfill via `/exports` (1 appel) plutôt que `/records` paginé | Quota 50 000/mois ; `/records` plafonné à 10 000 lignes | SCRUM-13 |
| 2026-11-26 | Accès au stockage uniquement via `get_store()` | Même code pour Parquet et PostgreSQL | CONTRIBUTING §2 |
| 2026-11-27 | Données stockées au **pas d'origine** ; le pas de modélisation est choisi par P2 en couche traitée | Ne pas perdre d'information à l'ingestion | SCRUM-45 |
| 2026-11-27 | Partition Parquet **par année** *(appliquée, à confirmer en équipe)* | ~5 400 petits fichiers si partition par jour | SCRUM-13 |
| 2026-12-10 | `configs/reference_events.yaml` = **source unique** du catalogue d'événements ; `expected_alert` = vérité terrain pour l'évaluation | Le code, les tests et les notebooks lisent déjà le YAML ; un CSV en parallèle finirait par diverger | SCRUM-15 |
| 2026-12-17 | `is_dst_transition` = jour local qui ne dure pas 24 h (23 h / 25 h) ; vacances scolaires par zone `is_school_holiday_A/B/C` | L'ancien calcul (décalage UTC à minuit) marquait aussi le lendemain et ratait le cas d'une seule ligne (API) | SCRUM-20 |
| 2026-12-17 | Consommation attendue = **régression additive** (profil pas horaire x type de jour, pas horaire x HDD/CDD, Fourier annuel, fériés, vacances x type de jour) sur 3 ans glissants + correction de niveau causale (médiane 7 j), **pas MSTL** | Hors échantillon, MSTL + météo restait ~3 fois moins précis que RTE ; la régression s'en approche (MAE 2025 : 1 313 MW contre 1 159 pour RTE) sans biais ([détails](https://github.com/Sathapana/jun25_alt2_mle_mlops_anomalies_elec/blob/main/docs/modele-consommation-attendue.md)) | SCRUM-22 |

## Questions ouvertes

| # | Question | Qui tranche | Échéance |
| :--- | :--- | :--- | :--- |
| Q1 | Pas de modélisation : rééchantillonner à 30 min, ou garder 15 min et adapter MSTL / J-7 selon le jeu ? | P2 | avant Step 10 (SCRUM-22) |
| Q2 | Rafraîchissement météo : endpoint Forecast (`minutely_15`) toutes les 15 min, ou toutes les heures avec l'ingestion éCO2mix ? | P3 | avant Step 18 (SCRUM-16) |
| Q3 | Exception à la relecture croisée pour les « tâches simples » (docs, typo, config) ? | Équipe | prochaine réunion |
| Q4 | Format de ticket et conventions de communication ([proposition](Conventions-equipe)) | Équipe | prochaine réunion |
| Q5 | Cibles chiffrées des métriques et noms des rôles P1–P4 dans [CADRAGE.md](https://github.com/Sathapana/jun25_alt2_mle_mlops_anomalies_elec/blob/main/CADRAGE.md) | Équipe | clôture Step 1 |
| Q6 | `cold_wave_feb_2012` : garder `expected_alert: true` ? Avec la météo, le pic du 08/02 (~102 GW) est prévisible (écart modèle/RTE ≈ -0,6 GW) : l'alerte pénaliserait un bon détecteur. À l'inverse, un record de consommation peut mériter une alerte opérationnelle même s'il est prévu ([détails](https://github.com/Sathapana/jun25_alt2_mle_mlops_anomalies_elec/blob/main/docs/modele-consommation-attendue.md)) | Équipe (catalogue : P2) | avant l'évaluation SCRUM-27 |
| Q7 | Données à fournir pour scorer en service : (a) `/detect` doit recevoir l'historique qui précède la période (J-7 : 7 jours, voir C11 ; `expected_model` : 8 jours pour la correction de niveau) ; (b) `expected_model` a besoin d'une **prévision** de température (HDD/CDD), pas seulement de l'observé (lien avec Q2) | (a) P4 ; (b) P1 | (a) SCRUM-18 / Step 13 ; (b) SCRUM-16 / Step 18 |
