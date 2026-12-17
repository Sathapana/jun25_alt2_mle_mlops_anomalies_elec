# Phase 2 — Production Preprocessing & Feature Engineering Pipeline (`SCRUM-14` / `SCRUM-20`)

**Date:** 2026-12-01  
**Proposed by:** Sathapana  
**References:** [docs/revue-litterature.md](revue-litterature.md) | [docs/eda-preprocessing-methodology.md](eda-preprocessing-methodology.md) | [docs/eda-findings.md](eda-findings.md)

---

## 1. Overview & Design Decisions

Implemented under `src/anomalies_elec/features/` (`calendar_fr.py`, `weather_features.py`, `preprocess.py`, `residuals.py`), this deterministic, idempotent pipeline operationalizes **Steps 1–6** of [docs/eda-preprocessing-methodology.md §3](eda-preprocessing-methodology.md#L74-L138) using the empirical thresholds calibrated in [docs/eda-findings.md](eda-findings.md) and the architectural principles of [docs/revue-litterature.md](revue-litterature.md):

1. **Step 1 — Temporal Standardization & Unified 30-min UTC Grid (*Hyndman & Athanasopoulos, FPP3*, [revue §2.1](revue-litterature.md#L22-L38)):**
   - Standardizes `eco2mix-national-cons-def` and `eco2mix-national-tr` onto a strict `:00` / `:30` **UTC** grid (`project.freq: "30min"` in [configs/default.yaml](../configs/default.yaml)), eliminating March/October DST index breaks on fixed-lag seasonal lookups while preserving local time (`hour_local`, `local_slot`, `is_dst_transition`).
   - Resolves open team question **Q1** by aligning modeling to the native 30-min cadence of `consommation` in `cons-def` (while keeping raw `realtime.py` and `backfill_weather` pinned at `15min`), and coerces `"ND"` and string-typed sub-sector columns via `pd.to_numeric(..., errors="coerce")`.
2. **Step 2 — Automated Data Quality Gate (*Evidently AI — Data Drift in ML*, [revue §2.6](revue-litterature.md#L108-L131)):**
   - Enforces the *"Data Quality before Anomaly/Drift"* golden rule by running `apply_quality_checks(..., expected_freq="30min")` **before** imputation or modeling, preserving `quality_flag` (`OK`, `MISSING_GAP`, `MISSING_VALUE`, `OUT_OF_BOUNDS`, `FROZEN_SENSOR`) and `dq_valid` so measurement-chain failures are never misclassified as grid anomalies.
3. **Step 3 — Controlled Short-Gap Imputation ([methodology Step 3](eda-preprocessing-methodology.md#L101-L104)):**
   - Reindexes onto a complete 30-min UTC grid and applies time-weighted linear interpolation **only** to interior gaps $\le 60\text{ min}$ ($\le 2$ steps, setting `is_imputed = True`, healing the 15 annual October 1h winter DST gaps). Multi-hour outages ($> 60\text{ min}$) remain masked as `NaN` so interpolation never fabricates artificial straight-line seasonal artifacts.
4. **Step 4 — Extended French Calendar & Exogenous Weather Features (*Meta Prophet* principles without `CmdStan` + *Evidently AI*, [revue §2.3 & §2.6](revue-litterature.md#L58-L71)):**
   - Extracts deterministic calendar features lightweightly via `holidays` and `vacances-scolaires-france` (avoiding `CmdStan` compilation overhead): `is_holiday_fr`, `is_bridge_day`, `is_dst_transition`, `hour_local`, `local_slot`, `day_of_week_local`, `day_of_week_effective` (holidays → `6`, bridges → `5`, cutting special-day $J-7$ MAE by `-51.6%`), `holiday_window` ($\in [-2, +2]$ days), and `school_holiday_weight` (zones A/B/C).
   - Joins Open-Meteo `"FR"` `temperature_2m` and computes `temp_ewma_24h` (`span=48`), `hdd` ($T_{\text{heat}} = 15.1^\circ\text{C}$), and `cdd` ($T_{\text{cool}} = 21.7^\circ\text{C}$) so downstream detectors and Level 3 monitoring can separate weather-driven **Data Drift** from structural **Concept Drift**.
5. **Step 5 — Canonical Nixtla Schema & Variance Stabilization (*Nixtla StatsForecast* & *Hyndman FPP3*, [revue §2.1–2.2](revue-litterature.md#L28-L55)):**
   - Persists `(unique_id, ds, y)` in atomic annual UTC Parquet partitions (`data/processed/level=national/year=YYYY/data.parquet`), keeping `unique_id="FR"` aligned with `01_schema.sql` and `weather.parquet` for seamless Level 2 regional fleet scaling.
   - Keeps `y` in raw MW for contract compatibility and adds `y_boxcox` ($\lambda = 0.19$ from Guerrero's criterion) plus `y_lag_effective_7d`.
6. **Step 6 Handoff — Decoupled Modeling Layer (*Nixtla*, *Hundman et al. Telemanom*, *LinkedIn Luminol*, [revue §2.2, §2.4, §2.5](revue-litterature.md#L74-L105)):**
   - [configs/default.yaml](../configs/default.yaml) sets `weekly_lag_steps: 336`, `mstl_season_lengths: [48, 336]`, and `ewma_span: 2` (`1 h` at `30min`), handing off cleanly to P2's decoupled `src/anomalies_elec/models/` layer (`baselines.py`, `deseasonalize.py`, `thresholding.py`, `correlator.py`).

---

## 2. CLI Usage & Partitioned Output

```bash
# Run full national preprocessing (reads local raw cons-def + tr + weather.parquet)
uv run python -m anomalies_elec.features.preprocess
```

Outputs are written atomically as annual UTC Parquet partitions under:
- `data/processed/level=national/year=YYYY/data.parquet`
- `data/processed/level=national/_preprocessing_report.json`

Read back in Python via `read_processed_partitions(Path("data/processed/level=national"))`.

### Observed Real-Data Execution (`2026-12-01`, idempotent across 2 consecutive runs)

| Metric | Value |
| :--- | :--- |
| **Total rows (`30min` UTC)** | `261,548` (`2011-12-31T23:00:00+00:00` → `2026-12-01T20:30:00+00:00`) |
| **`quality_flags`** | `OK`: `261,502` · `MISSING_GAP`: `45` · `MISSING_VALUE`: `1` |
| **`is_imputed_count`** | `31` (`15 × 2` October winter DST 1h gaps + `1` missing value on `2026-01-01`) |
| **`remaining_y_na`** | `0` |
| **`weather_non_null`** | `261,312` (weather archive covers through `2026-11-26 23:45Z`) |
| **`partitions_written`** | `16` annual partitions (`year=2011` → `year=2026`) |

---

## 3. Output Feature Schema (`level=national`)

| Column | Type | Description | Literature / Methodology Basis |
| :--- | :--- | :--- | :--- |
| `unique_id`, `ds`, `y` | `str`, `datetime64[ns, UTC]`, `float64` | Canonical Nixtla keys + consumption (MW) | Nixtla `StatsForecast` ([revue §2.2](revue-litterature.md#L50-L55)) |
| `prevision_j1`, `prevision_j` | `float64` | Official RTE forecasts (MW) | Level 1 Baseline contract |
| `quality_flag`, `is_imputed`, `dq_valid` | `str`, `bool`, `bool` | DQ audit status (`dq_valid == (quality_flag == "OK")`) | Evidently AI ([revue §2.6](revue-litterature.md#L114-L128)), [method Step 2–3](eda-preprocessing-methodology.md#L94-L104) |
| `is_holiday_fr`, `is_bridge_day`, `is_dst_transition` | `bool` | Core French calendar flags | Hyndman *FPP3* ([revue §2.1](revue-litterature.md#L29)), `Prophet` ([revue §2.3](revue-litterature.md#L65-L70)) |
| `hour_local`, `local_slot`, `day_of_week_local` | `int32` | `Europe/Paris` local time indices (`local_slot` $\in [0, 47]$) | [method Step 1](eda-preprocessing-methodology.md#L90-L92) |
| `day_of_week_effective` | `int32` | Holiday → `6`, Bridge → `5`, else `day_of_week_local` | [method Step 4](eda-preprocessing-methodology.md#L113-L114), `-51.6%` MAE gain |
| `holiday_window`, `school_holiday_weight` | `Int8`, `float64` | Offset $\in [-2, +2]$ to nearest holiday; zones A/B/C fraction | Taylor & Letham (`Prophet` windows, [revue §2.3](revue-litterature.md#L65-L70)) |
| `is_school_holiday_A`, `is_school_holiday_B`, `is_school_holiday_C` | `bool` | School vacation flag per zone (`vacances-scolaires-france`), SCRUM-20 | [method Step 4](eda-preprocessing-methodology.md#L113-L114) |
| `temperature_2m`, `temp_ewma_24h`, `hdd`, `cdd` | `float64` | Open-Meteo `"FR"` temp, 24h thermal inertia, degree-days | Evidently AI ([revue §2.6](revue-litterature.md#L129)), [method Step 4](eda-preprocessing-methodology.md#L115-L117) |
| `y_lag_effective_7d`, `y_boxcox` | `float64` | Effective regime lag; Box-Cox ($\lambda = 0.19$) | Hyndman *FPP3* ([revue §2.1](revue-litterature.md#L28-L29)), [method Step 5](eda-preprocessing-methodology.md#L123-L124) |

---

## 4. Phase 2 Literature & Methodology Compliance Audit

| Methodology Step (`eda-preprocessing-methodology.md` §3) | Phase 2 Status | Implementation & Conscious Adaptations / Scope Boundaries |
| :--- | :---: | :--- |
| **Step 1: Temporal Standardization & Partitioning** | **Followed (Adapted)** | `standardize_raw_eco2mix` + `write_processed_partitions` (`level=national/year=YYYY/`). Adapted from `15min` to `30min` UTC per Phase 1 Q1 verdict; preserves `hour_local` & `is_dst_transition`. |
| **Step 2: Automated Data Quality Gate (*Evidently AI*)** | **Followed (Scoped)** | `apply_quality_checks(..., expected_freq="30min")` enforces schema, physical bounds `[15000, 120000]` MW, frozen sensors (`max_frozen_steps=4`), and `"ND"` coercion. Live API freshness SLA belongs to P1/P4 real-time monitoring (`realtime.py` / `monitoring/`). |
| **Step 3: Controlled Gap Handling** | **Followed (Adapted)** | `impute_short_gaps` interpolates interior gaps $\le 60\text{ min}$ ($\le 2$ steps at `30min`) with `is_imputed=True` and leaves $> 60\text{ min}$ masked as `NaN`. |
| **Step 4: Calendar & Weather Features (*Prophet* / *FPP3*)** | **Followed** | `calendar_fr.py` + `weather_features.py` implement all proposed features (`is_holiday_fr`, `is_bridge_day`, `holiday_window`, `school_holiday_weight` via `vacances-scolaires-france`, `day_of_week_effective`, `hdd`, `cdd`, `temp_ewma_24h`) without `CmdStan`. |
| **Step 5: Canonical Nixtla Output (*StatsForecast*)** | **Followed (Adapted)** | `preprocess.py` outputs `(unique_id, ds, y)` + `y_boxcox` ($\lambda=0.19$) + `y_lag_effective_7d`. Uses `unique_id="FR"` (matching `01_schema.sql` & `weather.parquet`) instead of `"FR_conso"`. |
| **Step 6: Residual Extraction & EWMA (*Telemanom* / *Luminol*)** | **Followed** | `features/residuals.py` (`python -m anomalies_elec.features.residuals`) runs robust `StatsForecast MSTL [48, 336]` (`level=[99]`, `stl_jump=10`, `35d` chunk context, optional `--use-boxcox`), extracts all 4 parallel error streams (`err_j7_effective`, `err_rte`, `err_mstl`, `err_mstl_deriv`), and applies EWMA (`span=2`), handing off cleanly to P2's `models/thresholding.py` & `models/correlator.py`. |

---

## 5. Step 6 CLI & Observed Residual Metrics (`level=national_residuals`)

```bash
# Full 2012-2026 extraction (default: robust=True, raw MW)
uv run python -m anomalies_elec.features.residuals

# Optional slice or Box-Cox inverse-transformed intervals
uv run python -m anomalies_elec.features.residuals --start-date 2022-01-01 --use-boxcox
```

### Observed Real-Data Execution (`2026-12-01`, `261,548` rows, `247.85 s`, `16` partitions)

- **Configuration:** `robust=True`, `stl_jump=10`, `chunk_context_days=35`, `use_boxcox=False`, `level=99`, `ewma_span=2`.
- **99% Interval Exceedances (`mstl_outside_99`):** `6,836` points (`2.614%` > `1%` Gaussian expectation, confirming heavy tails).

| Error Stream | $N$ | MAE (MW) | RMSE (MW) | $\|e\|_{99\%}$ (MW) | Excess Kurtosis | Literature Basis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`residual_mstl`** ($R_t$) | `261,548` | `178.09` | `296.38` | `1,146.95` | `27.14` | Hyndman (*FPP3*) + Nixtla (`StatsForecast`) |
| **`ewma_err_mstl`** (`span=2`) | `261,548` | `178.09` | `266.20` | `1,008.51` | `36.42` | Hundman et al. (*NASA Telemanom*) |
| **`err_mstl_deriv`** ($|\Delta R_t|$) | `261,547` | `232.25` | `381.70` | `1,364.05` | `76.65` | LinkedIn (`Luminol` derivative score) |
| **`err_rte`** ($|y_t - \hat{y}_t^{\text{RTE}}|$) | `261,518` | `780.23` | `1,615.66` | `3,055.00` | `1,214.77` | Level 1 RTE Baseline |
| **`err_j7_effective`** | `261,212` | `3,305.08` | `4,834.91` | `15,843.78` | `4.26` | Calendar-adjusted $J-7$ Baseline |

---

## 6. References

1. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice (3rd ed.)*, Chapter 3: Time series decomposition. [otexts.com/fpp3](https://otexts.com/fpp3/decomposition.html)
2. Nixtla. *StatsForecast — Anomaly Detection Tutorial*. [nixtlaverse.nixtla.io](https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/anomalydetection.html)
3. Taylor, S. J., & Letham, B. (2018). *Forecasting at scale* (`Prophet`). [github.com/facebook/prophet](https://github.com/facebook/prophet)
4. LinkedIn. *Luminol: Anomaly Detection and Correlation Library*. [github.com/linkedin/luminol](https://github.com/linkedin/luminol)
5. Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (KDD 2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (`NASA Telemanom`). [arXiv:1802.04431](https://arxiv.org/abs/1802.04431)
6. Evidently AI. *What is data drift in ML, and how to detect and handle it*. [evidentlyai.com/ml-in-production/data-drift](https://www.evidentlyai.com/ml-in-production/data-drift)
