# Level 1 Baselines & Benchmark (`SCRUM-17`)

**Date:** 2026-12-04  
**Branch:** `feat/p2-SCRUM-17-baselines`  
**Notebook:** [05_baselines_pipeline_explainability.ipynb](../notebooks/05_baselines_pipeline_explainability.ipynb)  
**References:** [docs/eda-findings.md](eda-findings.md) | [docs/preprocessing-pipeline.md](preprocessing-pipeline.md) | [configs/reference_events.yaml](../configs/reference_events.yaml) | [01_schema.sql](../docker/postgres/init/01_schema.sql)

---

## 1. Overview, Design Decisions & Step 3 Data Contract

Implemented in [src/anomalies_elec/models/baselines.py](../src/anomalies_elec/models/baselines.py) and wired into [src/anomalies_elec/pipelines/train_flow.py](../src/anomalies_elec/pipelines/train_flow.py), the two Level 1 baselines establish the quantitative floor that Step 10 (`SCRUM-22`, MSTL) and Step 11 (`SCRUM-23`, Dynamic Thresholding) must improve upon:

1. **`WeeklyLagBaseline` (`baseline_j7` & `baseline_j7_strict`)**
   - Aligned to the unified **`30min` UTC grid** (`weekly_lag_steps: 336` in [configs/default.yaml](../configs/default.yaml), per Phase 1 Q1 verdict; configurable back to `672` for `15min`).
   - **Calendar-aware by default (`weekly_lag_calendar_aware: true`):** Uses `y_lag_effective_7d` (or computes the causal lag within `(unique_id, day_of_week_effective, local_slot)`) so French public holidays and bridge days (*ponts*) are compared to rest-day regimes rather than standard working weekdays. Set `calendar_aware=False` (`baseline_j7_strict`) to isolate pure 7-day positional persistence.
   - **Strictly causal warm-up:** Removes the previous `transform("median")` future-data leakage. The first `336` warm-up steps remain `NaN` (`weekly_lag_fallback_expanding_median: false`), with an opt-in causal prior-only expanding median (`shift(1).expanding().median()`) for short (< 7 day) inference windows.
2. **`RTEForecastBaseline` (`baseline_rte`, `baseline_rte_j`, `baseline_rte_j1`)**
   - Configurable via `rte_forecast_source: "auto" | "j" | "j1"` (`"auto"` prefers `prevision_j`, falling back to `prevision_j1`).
   - **No silent `.fillna(y)`:** Missing forecasts remain `y_hat = NaN` / `residual = NaN` and are tagged `forecast_source_used = "missing"` so telemetry or publication gaps are never disguised as zero-error observations.
   - **Causal Forecast Sanity Guard (`rte_sanitize_forecasts: true`):** Masks out-of-bounds forecasts (`< 15,000 MW` or `> 120,000 MW`, e.g. `prevision_j = 0.0`) and strictly causal constant-slope linear ramps (`>= 6` consecutive steps with `|Δ²forecast| <= 1.5 MW` and `|Δforecast| > 0`, e.g. archived 24-hour linear interpolations), tagging each row with `forecast_quality_flag` (`OK`, `FALLBACK_INVALID_J`, `INVALID_BOUNDS`, `INVALID_LINEAR_RAMP`, `MISSING`).
   - **Unadjusted raw residuals (`y - y_hat`):** Preserves RTE's real-world forecast bias for transparent benchmarking and drift monitoring.
3. **`NaN`-Safe Dynamic Thresholding ([src/anomalies_elec/models/thresholding.py](../src/anomalies_elec/models/thresholding.py))**
   - `DynamicThresholdDetector` excludes `NaN` warm-up and missing-forecast points from `mu`/`sigma` threshold calibration, keeps `ewma_error = NaN` on missing points, and enforces `is_anomaly = False` when `residual` is `NaN` or `quality_flag != "OK"`.

### Pipeline & Step 3 `alerts` Contract

Rather than duplicating thresholding logic inside two monolithic scoring functions or maintaining a redundant `scores` table, both baselines expose a uniform `compute_residuals(df)` interface and share the exact same scoring engine (`DynamicThresholdDetector`) via `evaluate_detector()` and `run_detection_pipeline()`, emitting the canonical Step 3 `alerts` schema ([01_schema.sql](../docker/postgres/init/01_schema.sql) & [CONTRIBUTING.md §2.2](../CONTRIBUTING.md)):

```mermaid
flowchart LR
    P["Processed Parquet<br/>(level=national, 30min UTC)"] --> B["WeeklyLagBaseline /<br/>RTEForecastBaseline<br/>(y_hat, residual)"]
    B --> DT["DynamicThresholdDetector<br/>(EWMA span=2, NaN-safe,<br/>z in [2..10], pruning p=0.13)"]
    DT --> S["Step 3 `alerts` Schema<br/>(alert_id, ewma_error, threshold_eps,<br/>anomaly_score, is_anomaly, quality_flag)"]
    S --> DB["get_store().upsert_alerts()"]
```

---

## 2. CLI Usage & Configuration

```bash
# Run full comparative benchmark on data/processed/level=national
uv run python -m anomalies_elec.models.baselines

# Restrict evaluation to a custom UTC window
uv run python -m anomalies_elec.models.baselines --start-date 2022-01-01 --end-date 2026-12-01
```

Outputs are written to `data/processed/baselines/_baselines_report.json`. Configuration keys live under `models:` in [configs/default.yaml](../configs/default.yaml):
- `weekly_lag_steps: 336`
- `weekly_lag_calendar_aware: true`
- `weekly_lag_fallback_expanding_median: false`
- `rte_forecast_source: "auto"`
- `rte_sanitize_forecasts: true` (`[15000.0, 120000.0] MW`, `rte_linear_ramp_min_steps: 6`, `rte_linear_ramp_tol_mw: 1.5`)
- `alert_budget_per_week: 5`

---

## 3. Comparative Benchmark Results (`level=national`)

Evaluated on **`261,548` observations** (`2011-12-31T23:00:00+00:00` → `2026-12-01T20:30:00+00:00`, `30min` UTC) and on the post-2022 regime (**`86,202` observations**, `2022-01-01` → `2026-12-01`).

### 3.1. Full History (`2011-12-31` → `2026-12-01`, `261,548` rows)

| Detector | Valid / Missing | MAE (MW) | RMSE (MW) | Bias (MW) | $\|e\|_{95\%}$ (MW) | $\|e\|_{99\%}$ (MW) | Excess Kurtosis | Special-Day MAE (MW) | $\epsilon^*$ (MW) | Alert Episodes (/wk) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_j7_strict`** | `261,212` / `336` | `3,498.98` | `5,103.68` | `-1.73` | `11,196.00` | `16,517.89` | `2.60` | `5,736.74` | `27,584.24` | `0` (`0.000`) |
| **`baseline_j7`** (cal-aware) | `261,212` / `336` | `3,305.08` | `4,834.91` | `-1.73` | `10,699.00` | `15,843.78` | `2.77` | **`2,759.86`** | `26,188.77` | `0` (`0.000`) |
| **`baseline_rte`** (`auto`) | `261,476` / `72` | **`750.99`** | **`997.48`** | `+525.27` | **`2,051.00`** | **`3,013.00`** | `1.73` | **`775.72`** | `6,742.54` | `0` (`0.000`) |
| **`baseline_rte_j1`** (`J-1`) | `261,392` / `156` | `943.93` | `1,256.85` | `+489.37` | `2,582.00` | `3,809.00` | `1.56` | `1,260.53` | `8,468.77` | `0` (`0.000`) |

### 3.2. Post-2022 Regime (`2022-01-01` → `2026-12-01`, `86,202` rows)

| Detector | Valid / Missing | MAE (MW) | RMSE (MW) | Bias (MW) | $\|e\|_{95\%}$ (MW) | $\|e\|_{99\%}$ (MW) | Excess Kurtosis | Special-Day MAE (MW) | $\epsilon^*$ (MW) | Alert Episodes (/wk) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_j7_strict`** | `85,866` / `336` | `3,384.22` | `4,984.96` | `+0.89` | `10,930.75` | `16,505.35` | `3.10` | `5,385.73` | `28,033.29` | `0` (`0.000`) |
| **`baseline_j7`** (cal-aware) | `86,202` / `0` | `3,241.88` | `4,808.42` | `+24.23` | `10,664.00` | `16,303.00` | `3.37` | **`2,955.65`** | `26,274.72` | `0` (`0.000`) |
| **`baseline_rte`** (`auto`) | `86,150` / `52` | **`1,100.91`** | **`1,382.73`** | `+958.91` | **`2,680.00`** | **`3,642.00`** | `0.77` | **`1,137.18`** | `5,823.98` | `0` (`0.000`) |
| **`baseline_rte_j1`** (`J-1`) | `86,150` / `52` | `1,238.68` | `1,586.56` | `+927.30` | `3,184.00` | `4,359.00` | `0.81` | `1,731.30` | `6,934.45` | `1` (`0.004`) |

**Key empirical takeaways:**
- **Calendar-aware $J-7$ gain:** Remapping holidays and bridge days cuts special-day MAE by **`51.9%`** on full history (`5,736.74 → 2,759.86 MW`) and **`45.1%`** post-2022 (`5,385.73 → 2,955.65 MW`).
- **RTE Forecast Sanity Guard impact:** Before sanitization, `141` rows with `prevision_j == 0.0 MW` (`2015-03-17`, `2021-04-10..11`) and `42` rows of archived 24h linear interpolation (`2022-06-03`) inflated `baseline_rte` RMSE to `1,615.66 MW` and excess kurtosis to `931.82`, triggering `2` false feed-glitch episodes. With causal sanitization + `J-1` fallback (`OK`: `261,335`, `FALLBACK_INVALID_J`: `141`, `INVALID_LINEAR_RAMP`: `42`, `MISSING`: `30`; `126` `INVALID_LINEAR_RAMP` rows on `baseline_rte_j1`), `baseline_rte` RMSE drops **38.3%** (`1,615.66 → 997.48 MW`), kurtosis drops to **`1.73`**, and false feed-glitch alerts drop to **`0`**. Meanwhile, `baseline_rte_j1` post-2022 cleanly surfaces `1` real calendar-regime episode (`9` points, `2024-05-08 11:30–15:30Z`, Ascension bridge eve).
- **RTE Bias Drift:** `baseline_rte` exhibits a systematic positive under-prediction bias (`+525.27 MW` full history, rising to **`+958.91 MW`** post-2022).
- **Alert budget compliance:** All variants remain well below the `5` alerts/week operational ceiling (`0.000`–`0.004` episodes/week).

---

## 4. Explainability & Forensic Root-Cause Taxonomy

Full interactive walkthroughs and the reusable `explain_timestamp()` attribution helper are implemented in [05_baselines_pipeline_explainability.ipynb](../notebooks/05_baselines_pipeline_explainability.ipynb).

### 4.1. Calendar-Aware vs. Strict $J-7$ (May 2024 Ascension Super-Bridge)
Remapping May 8–9 public holidays to Sunday (`6`) and the May 10 bridge day to Saturday (`5`) prevents ~10–15 GW false weekday-to-holiday residual spikes:

![Ascension Super-Bridge Week: Strict J-7 vs Calendar-Aware J-7](assets/baselines/05_j7_calendar_explainability.png)

### 4.2. RTE Forecast Sanity Guard & Annual Bias Drift
Visualizing the `2015-03-17` zeroed forecast (`FALLBACK_INVALID_J`), the `2022-06-03` 24-hour linear interpolation ramp (`INVALID_LINEAR_RAMP`), and the post-2022 positive bias shift (`+525 → +959 MW`):

![RTE Forecast Sanity Guard Forensics and Annual Bias Drift](assets/baselines/05_rte_sanity_guard_forensics.png)

### 4.3. Telemanom Scoring Mechanics (`2024-05-08` Ascension Bridge Eve)
Inspecting EWMA error smoothing (`span=2`), threshold $\epsilon^* = 6,934.45\text{ MW}$, and Hundman's 33-step non-parametric objective curve $\text{score}(z)$ on the real post-2022 `baseline_rte_j1` episode (`+7,171` to `+8,054 MW`):

![Telemanom DynamicThresholdDetector Scoring Mechanics on May 8, 2024](assets/baselines/05_telemanom_scoring_mechanics.png)

### 4.4. Forensic Root-Cause Taxonomy (`explain_timestamp()`)

| Root-Cause Category | Concrete Example (UTC) | Observed Signature | Appropriate Operational Action |
| :--- | :--- | :--- | :--- |
| **Forecast Feed Glitch** | `2015-03-17 12:00Z` (`prevision_j=0`), `2022-06-03 02:30Z` (24h ramp) | `forecast_quality_flag` in `FALLBACK_INVALID_J` / `INVALID_LINEAR_RAMP` | Technical Forecast-Feed Alert; fallback to `J-1` / `MSTL` |
| **Structural / Social Shock** | `2020-03-17 07:00Z` (COVID-19 Day 1: `+10,299 MW`), `2024-05-08 13:30Z` (`+8,054 MW`) | Large `baseline_rte_j1` residual with `quality_flag == "OK"` | Grid Anomaly Alert + P4 Drift Monitoring (`+959 MW` post-2022 bias) |
| **Weather / Thermal Shift** | `2022-12-25 09:00Z` (`-27,038 MW` on `baseline_j7`) | $\Delta T_{7d} = +9.85^\circ\text{C}$ ($\approx 2{,}270\text{ MW}/^\circ\text{C}$ thermosensitivity) | Replace $J-7$ with weather-aware MSTL (`SCRUM-22`) |
| **Calendar / Supply-Side** | `2024-01-08 08:30Z` (`+28,424 MW` on `baseline_j7_strict`), `industrial_strike_mar_2023` | Weekday compared to Jan 1 holiday, or generation-mix shift | Use `calendar_aware=True` + Level 2 production/exchange `correlator.py` |

![Forensic Case Studies: COVID-19, Christmas Warm Snap, New Year Collision, Ascension Eve](assets/baselines/05_forensic_case_studies.png)

---

## 5. Official Reference Events Audit ([configs/reference_events.yaml](../configs/reference_events.yaml))

| Event ID | Window (local Paris dates) | `baseline_j7_strict` MAE / Max (MW) | `baseline_j7` MAE / Max (MW) | `baseline_rte` MAE / Max (MW) | `baseline_rte_j1` MAE / Max (MW) | Episodes (All) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cold_wave_feb_2012`** | `2012-02-01` → `02-14` (`672` rows) | `10,472.21` / `22,790.0` | `10,472.21` / `22,790.0` | **`629.08`** / `2,672.0` | `1,182.01` / `4,277.0` | `0` |
| **`august_15_weekend`** | `2023-08-12` → `08-16` (`240` rows) | `1,028.62` / `5,624.0` | `985.55` / `2,738.0` | **`732.90`** / `2,407.0` | `970.70` / `3,269.0` | `0` |
| **`heatwave_aug_2023`** | `2023-08-18` → `08-25` (`384` rows) | `4,203.50` / `12,760.0` | `3,643.67` / `9,430.0` | **`607.26`** / `2,091.0` | `966.46` / `3,521.0` | `0` |
| **`industrial_strike_mar_2023`** | `2023-03-07` → `03-10` (`192` rows) | `9,333.71` / `15,452.0` | `9,333.71` / `15,452.0` | **`1,928.38`** / `4,123.0` | `1,934.32` / `6,339.0` | `0` |

> **Note (revue SCRUM-17) :** les dates du catalogue sont des jours locaux. `evaluate_reference_events` construit désormais la fenêtre de minuit local à minuit local (exclu), convertie en UTC. Les chiffres ci-dessus ont été calculés avant cette correction (fenêtre en minuit UTC, décalée de 1 h en hiver et 2 h en été) : écart négligeable sur ces fenêtres de plusieurs jours, mais la correction compte pour les événements d'un jour (fériés, changements d'heure).

![Official Reference Events: J-7 vs RTE Baselines](assets/baselines/05_reference_events_baselines.png)

---

## 6. Handoff to Step 10 (`SCRUM-22`), Step 11 (`SCRUM-23`) & Verification

1. **Quantitative floor for Step 10 (`SCRUM-22` — Seasonal Expected Load / MSTL):**
   - Naive $J-7$ suffers large weather-driven errors during cold waves (`10,472 MW` MAE in Feb 2012) and heatwaves (`3,644 MW` MAE in Aug 2023).
   - RTE's own operational forecast (`751 MW` MAE full history, `1,101 MW` post-2022) sets the production reference floor, while `MSTL` residuals already showed `178 MW` MAE in Phase 2 extraction ([docs/preprocessing-pipeline.md](preprocessing-pipeline.md)).
2. **Thresholding insight for Step 11 (`SCRUM-23` — Dynamic Thresholding):**
   - Fitting a single global `DynamicThresholdDetector` across 14 years (`261k` rows) inflates `sigma` and produces a high global $\epsilon^*$ (`6,743 MW` for `baseline_rte`, `26,189 MW` for `baseline_j7`), yielding `0` alerts on all 4 reference events. Step 11 should evaluate **rolling-window** threshold calibration so localized shocks (e.g., the Feb 8 `102 GW` peak or `industrial_strike_mar_2023` supply drops) are surfaced cleanly within the `5` episodes/week budget.
3. **Verification (`feat/p2-SCRUM-17-baselines`):**
   - `uv run ruff check src/ tests/ dags/` & `uv run ruff format --check src/ tests/ dags/` → `0` errors.
   - `uv run pytest -v` → **`56 passed`** (including 11 synthetic unit tests in [tests/test_baselines.py](../tests/test_baselines.py) covering causal warm-up, calendar-aware $J-7$, RTE Sanity Guard, and Step 3 `alerts` schema persistence via `get_store().upsert_alerts()`).
