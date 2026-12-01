# Phase 1 Exploratory Data Analysis (EDA) — Key Findings & Parameterization Handoff

**Date:** 2026-12-01  
**Proposed by:** Sathapana  
**Literature Review:** [docs/revue-litterature.md](revue-litterature.md)  
**Methodology:** [docs/eda-preprocessing-methodology.md](eda-preprocessing-methodology.md)  
**Notebooks:**
- [00_know_data.ipynb](../notebooks/00_know_data.ipynb) *(Start here — newcomer data orientation)*
- [01_data_quality_audit.ipynb](../notebooks/01_data_quality_audit.ipynb)
- [02_distribution_thermosensitivity.ipynb](../notebooks/02_distribution_thermosensitivity.ipynb)
- [03_seasonality_calendar.ipynb](../notebooks/03_seasonality_calendar.ipynb)
- [04_baselines_events_correlation.ipynb](../notebooks/04_baselines_events_correlation.ipynb)

---

## Executive Summary

Across **14+ years** of French national electricity telemetry (`2011-12-31 23:00 UTC` to `2026-12-01 20:30 UTC`), unifying `eco2mix-national-cons-def` (`514,212` raw rows) and `eco2mix-national-tr` (`8,824` published raw rows) onto a **30-minute UTC grid (`:00` and `:30`)** yields **`261,518` observations** with exceptional data integrity (`99.994%` `OK` quality flags, median physical grid balance error `-1.0 MW`).

The empirical findings confirm every core architectural assumption of [docs/revue-litterature.md](revue-litterature.md) and [docs/eda-preprocessing-methodology.md](eda-preprocessing-methodology.md), directly resolve open team question **Q1** (modeling cadence), and quantify exact thresholds for **Phase 2 Preprocessing** and **P2 Modeling**.

---

## 1. Cadence, Completeness & Data Quality Audit (Notebook 01)

Following **Evidently AI (*Data Drift in ML*)** ([revue-litterature.md §2.6](revue-litterature.md#L108-L131)) and [eda-preprocessing-methodology.md §2.1](eda-preprocessing-methodology.md#L27-L37), **Data Quality gates must execute before any anomaly detection or drift test** so measurement-chain failures (API dropouts, frozen sensors, `"ND"` strings) are never misclassified as physical grid anomalies:

| Metric | Observed Value | Operational Implication |
| :--- | :--- | :--- |
| **Raw `cons-def` rows / coverage** | `514,212` rows (`2011-12-31T23:00Z` → `2026-08-31T21:45Z`) | Actuals (`consommation`, generation) at **30 min** (`:00`, `:30`); RTE forecasts (`prevision_j1`, `prevision_j`) at **15 min**. |
| **Raw `national-tr` published rows** | `8,824` rows (`2026-08-31T22:00Z` → `2026-12-01T20:45Z`) | Native **15-min** cadence; `0` 30-min overlap with `cons-def` (clean handoff delta: `30 min`, `-1,746 MW`). |
| **Unified 30-min grid rows** | `261,518` rows (`OK`: `261,502`, `MISSING_GAP`: `15`, `MISSING_VALUE`: `1`) | All 15 `MISSING_GAP` rows correspond to the annual October DST winter transition (1 h missing at source); 1 `MISSING_VALUE` (`2026-01-01 00:00` Paris). |
| **Frozen sensor runs** | `0` runs at $k \ge 3$ and $0$ at $k \ge 4$ | `max_frozen_steps: 4` yields zero false positives on clean national history. |
| **Literal `"ND"` string pollution** | `gaz_cogen`: `17,568` · `ech_comm_allemagne_belgique`: `28` | Must apply `pd.to_numeric(..., errors="coerce")` in Phase 2 preprocessing. |
| **Physical grid balance residual** | Median `-1.0 MW`, IQR `61.0 MW`, p01 `-152.0 MW`, p99 `+15.0 MW` | `pompage` is stored negative; `Cons - sum(Generation + Exchanges + Pompage) ≈ 0` holds across 2012–2026. |

- **Feedback Delay ($M+1$) Readiness (*Evidently AI*, [revue-litterature.md §2.6](revue-litterature.md#L119-L130)):** Because `eco2mix-national-tr` is a rolling window that drops off once consolidated data is published (`overlap_30min_count = 0` at `2026-12-01`), archiving raw `national_tr` responses locally is mandatory to enable the Level 3 $M+1$ audit (`consolidated_audit.py`).

![Raw cons-def completeness by year](assets/eda/01_completeness_by_year.png)

![Grid balance residual across 2012-2026](assets/eda/01_grid_balance_residual.png)

![Consolidated to real-time handoff continuity](assets/eda/01_tr_vs_consdef_handoff.png)

---

## 2. Distribution, Box-Cox Variance & Thermosensitivity (Notebook 02)

### 2.1. Multi-Year Structural Shifts & Variance Scaling (*Hyndman & Athanasopoulos, FPP3*)
Following **Hyndman & Athanasopoulos (*FPP3*, Chap. 3)** ([revue-litterature.md §2.1](revue-litterature.md#L22-L38)) and [eda-preprocessing-methodology.md §2.2](eda-preprocessing-methodology.md#L39-L45), we tested whether seasonal amplitude scales with the mean load level and estimated the variance-stabilizing Box-Cox parameter $\lambda$ prior to decomposition:
- **Structural demand drops:** Annual mean load fell from `53,708 MW` (2019) to `50,841 MW` (2020 COVID-19), and shifted downward again during the 2022–2023 energy sobriety regime (`51,387 MW` in 2022 → `49,724 MW` in 2023 → `50,671 MW` in 2025).
- **Heteroscedasticity & Box-Cox $\lambda$:** Daily peak-to-trough amplitude correlates positively with daily mean load ($r = 0.368$; 30-day rolling std vs level $r = 0.209$). Guerrero's variance-stabilizing criterion yields **$\lambda = 0.19$** (profile MLE $\lambda = -0.21$).
  - **Recommendation:** Applying a mild Box-Cox ($\lambda \approx 0.2$ or $\log$) stabilizes winter vs summer variance before `MSTL` decomposition, though raw MW remains viable when paired with non-parametric dynamic thresholding.

![Amplitude vs level and Guerrero Box-Cox criterion](assets/eda/02_amplitude_vs_level_boxcox.png)

### 2.2. Thermosensitivity & Concept Drift (*Evidently AI* + Open-Meteo `"FR"`)
Fitting a piecewise-linear hinge model across `2012–2026` daily averages against population-weighted `"FR"` temperature ([eda-preprocessing-methodology.md §2.2 & Step 4](eda-preprocessing-methodology.md#L115-L117)):

| Model / Period | $T_{\text{heat}}$ (°C) | Heating Slope ($\text{MW}/^\circ\text{C}$) | $T_{\text{cool}}$ (°C) | Cooling Slope ($\text{MW}/^\circ\text{C}$) | Base Load (MW) | $R^2$ | RMSE (MW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Instantaneous $T_t$ (2012–2026)** | `15.28` | `2,206` | `22.03` | `591` | `43,803` | `0.825` | `4,449` |
| **$\text{EWMA}_{24\text{h}}(T_t)$ (2012–2026)** | `15.11` | `2,269` | `21.70` | `544` | `43,799` | **`0.840`** | **`4,252`** |
| **Pre-2022 (`2012–2021`, EWMA-24h)** | `15.29` | `2,288` | `21.63` | `579` | `44,313` | `0.850` | `4,263` |
| **Post-2022 (`2022–2026`, EWMA-24h)** | `14.95` | `2,145` | `21.64` | `676` | `42,631` | `0.857` | `3,554` |

- **Thermal inertia:** Smoothing temperature with $\text{EWMA}_{24\text{h}}$ (`span=48` at 30 min) improves explained variance ($R^2$: `0.825 → 0.840`) and reduces daily RMSE by `197 MW`.
- **Data Drift vs Concept Drift (*Evidently AI*, [revue-litterature.md §2.6](revue-litterature.md#L115-L129)):** Extreme cold or hot weather moves demand *along* the stable piecewise curve (legitimate **Data Drift**). By contrast, comparing `2012–2021` vs `2022–2026` reveals a structural **Concept Drift**: base load dropped by **`-1,682 MW`** (`44,313 → 42,631 MW`), winter heating sensitivity fell from `2,288` to `2,145 MW/°C` (energy sobriety), and summer cooling sensitivity rose from `579` to `676 MW/°C`.

![National thermosensitivity curve](assets/eda/02_thermosensitivity_curve.png)

![Pre-2022 vs Post-2022 thermosensitivity drift](assets/eda/02_thermosensitivity_shift_years.png)

---

## 3. Multi-Seasonality & French Calendar Profiling (Notebook 03)

- **Multi-Seasonal Periods (*Hyndman FPP3* & *Nixtla StatsForecast*, [revue-litterature.md §2.1–2.2](revue-litterature.md#L31-L55)):** FFT periodogram and ACF confirm sharp spectral peaks at **$m_1 = 48$** (`24h`, $\text{ACF}_{48} = 0.933$), **$m_1/2 = 24$** (`12h` double-peak harmonic, $\text{ACF}_{24} = 0.776$), **$m_2 = 336$** (`7d`, $\text{ACF}_{336} = 0.903$), and the annual cycle (`365.25d`), validating `MSTL(season_length=[48, 336])` on the 30-min grid (adapted from `[96, 672]` at 15 min).
- **French Holiday & Bridge Day Impact (*Taylor & Letham / Meta Prophet* principles without `CmdStan`, [revue-litterature.md §2.3](revue-litterature.md#L58-L71)):**
  - Weekday public holidays reduce daily load by **`-13.9%`** on average vs same-month normal weekdays (ranging from `-11.0%` on *Fête du Travail* to `-18.5%` on *Noël* and `-21.7%` on *Toussaint*).
  - Bridge days (*ponts*, `is_bridge_day`) reduce load by **`-8.1%`**.
- **Lightweight Calendar Feature Engineering:** Following [revue-litterature.md §2.3](revue-litterature.md#L70) (avoiding maintenance-mode `Prophet` / `CmdStan` C++ builds in favor of explicit calendar features), remapping public holidays to Sunday (`6`) and bridge days to Saturday (`5`) via `day_of_week_effective` slashes naive $J-7$ MAE on special days from **`5,696 MW` to `2,760 MW` (`-51.6%` error reduction)**.

![FFT Periodogram and ACF](assets/eda/03_periodogram_acf.png)

![Intra-day and intra-week load profiles](assets/eda/03_intraday_weekly_profiles.png)

![French holiday and bridge day load drops](assets/eda/03_calendar_holiday_bridge_impact.png)

---

## 4. Baselines, MSTL Residuals, Reference Events & Cross-Correlation (Notebook 04)

### 4.1. Residual Distributions & Justification for Telemanom Thresholding (*Nixtla* & *Hundman et al.*)

| Model (30-min UTC grid) | $N$ | MAE (MW) | RMSE (MW) | Bias (MW) | Excess Kurtosis | $\|e\|_{99\%}$ (MW) | Gaussian $3\sigma$ (MW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`WeeklyLagBaseline(336)` ($J-7$)** | `261,517` | `3,505` | `5,125` | `+15` | `2.68` | `16,714` | `15,374` |
| **`RTEForecastBaseline` ($J$)** | `261,517` | `780` | `1,616` | `+554` | `931.81` | `3,055` | `4,553` |
| **`RTEForecastBaseline` ($J-1$)** | `261,517` | `945` | `1,261` | `+489` | `1.83` | `3,825` | `3,487` |
| **`StatsForecast MSTL [48, 336]` (`2022–2026`)** | `86,202` | **`107`** | **`152`** | `+0.05` | **`7.16`** | **`515`** | `455` |

- **Canonical `StatsForecast MSTL` ([revue-litterature.md §2.2](revue-litterature.md#L44-L55)):** Using Nixtla's `(unique_id, ds, y)` schema, `MSTL(season_length=[48, 336])` fits `86,202` rows (`2022–2026`) in **`94.5 s`** with `MAE = 107 MW`.
- **Non-Parametric Dynamic Thresholding (*Hundman et al., KDD 2018 — NASA Telemanom*, [revue-litterature.md §2.5](revue-litterature.md#L89-L105)):** Every residual stream exhibits **positive excess kurtosis** (`7.16` for `MSTL`, `2.68` for $J-7$, `931.81` for RTE-$J$), with empirical 99th percentiles exceeding Gaussian $3\sigma$ bounds (`515 MW > 455 MW` for `MSTL`; `3,825 MW > 3,487 MW` for RTE $J-1$). This empirically invalidates static Gaussian $3\sigma$ rules and justifies **EWMA residual smoothing + non-parametric thresholding ($\epsilon^*$) + sequence pruning ($p = 0.13$)**.

![Baseline and MSTL Q-Q plots](assets/eda/04_baseline_residuals_qq.png)

### 4.2. Official Reference Events & Candidate Shocks
- Across the 4 official events in `configs/reference_events.yaml`, `MSTL [48, 336]` + `DynamicThresholdDetector(ewma_span=2)` tracks both `cold_wave_feb_2012` (peak `102,098 MW`, MAE `145 MW`) and `august_15_weekend` (`MAE 100 MW`) with `0` false-alarm storms on total load—directly confirming the literature requirement against continuous cold-wave or August-weekend false alarms ([revue-litterature.md §2.1 & §2.5](revue-litterature.md#L36-L37)).
- Notably, **`industrial_strike_mar_2023`** also shows `0` flagged points on total national consumption because supply-side strikes affect **generation mix and cross-border exchanges** while demand remains served—confirming that Level 2 must monitor production sectors alongside consumption.
- **Candidate additions recommended for `configs/reference_events.yaml` (SCRUM-15):** `covid_lockdown_mar_2020` (`2020-03-15` → `2020-04-15`, max $|R_t| = 1,654\text{ MW}$), `sobriety_winter_2022_23` (`2022-11-15` → `2022-12-15`, max $|R_t| = 893\text{ MW}$), `cold_wave_jan_2017` (`2017-01-15` → `2017-01-27`, max $|R_t| = 1,196\text{ MW}$), and `ascension_bridge_may_2024` (`2024-05-06` → `2024-05-12`, max $|R_t| = 675\text{ MW}$).

![Official reference events panel](assets/eda/04_reference_events_panel.png)

![Candidate reference shocks panel](assets/eda/04_candidate_shocks_panel.png)

### 4.3. Luminol-Inspired Lagged Cross-Correlation
Following **LinkedIn (`Luminol`)** ([revue-litterature.md §2.4](revue-litterature.md#L74-L86))—reimplementing derivative scoring ($\Delta R_t$) and lagged cross-correlation in NumPy/SciPy rather than importing the unmaintained `luminol` package—over `2022–2026` ($\pm 2\text{ h}$ lags), first-differenced `MSTL` consumption residuals show weak global baseline correlation at lag 0 (`ech_physiques`: `+0.050`, `hydraulique`: `+0.033`, `nucleaire`: `+0.029`). Normal-regime fluctuations are therefore uncorrelated, making sharp **event-window cross-correlation spikes** a clean root-cause signal for Level 2 `correlator.py`.

![Lagged cross-correlation between consumption residual and generation sectors](assets/eda/04_sector_cross_correlation.png)

---

## 5. Literature & Methodology Compliance Audit

| Literature / Methodology Item | Phase 1 Status | Evidence & Conscious Adaptations / Scope Boundaries |
| :--- | :---: | :--- |
| **Evidently AI** — Data Quality before Anomaly/Drift & $M+1$ Feedback Delay ([revue §2.6](revue-litterature.md#L108-L131), [method §2.1](eda-preprocessing-methodology.md#L27-L37)) | **Followed** | Executed `apply_quality_checks` (`261,502 OK`, `15 MISSING_GAP`, `1 MISSING_VALUE`, `0 FROZEN_SENSOR`), `"ND"` audit, grid balance (`-1.0 MW` median), and `cons-def`/`tr` handoff. `overlap_30min_count = 0` today; $M+1$ revision audit awaits archived `national_tr` overlap (Level 3). |
| **Hyndman & Athanasopoulos (*FPP3*)** — Additive vs Multiplicative, Box-Cox $\lambda$, Robust MSTL on $R_t$ ([revue §2.1](revue-litterature.md#L22-L38), [method §2.2–2.3](eda-preprocessing-methodology.md#L39-L55)) | **Followed (Adapted)** | Tested amplitude-level scaling ($r = 0.368$) and Box-Cox ($\lambda_{\text{Guerrero}} = 0.19$, $\lambda_{\text{MLE}} = -0.21$); validated seasonalities via FFT/ACF. Adapted `MSTL` periods from `[96, 672]` (15 min) to **`[48, 336]` (30 min)** to match native `cons-def` consumption cadence (resolving **Q1**). |
| **Nixtla (`StatsForecast`)** — Canonical `(unique_id, ds, y)` & `MSTL` ([revue §2.2](revue-litterature.md#L41-L55), [method §2.4](eda-preprocessing-methodology.md#L56-L68)) | **Followed (Partial)** | Used canonical `(unique_id, ds, y)` schema and `StatsForecast MSTL` (`MAE = 107 MW`). `level=[99]` probabilistic intervals & regional `unique_id` fleet deferred to P2 / Level 2. |
| **Meta (`Prophet`)** — Holidays, bridge windows & exogenous weather without `CmdStan` ([revue §2.3](revue-litterature.md#L58-L71), [method §2.3](eda-preprocessing-methodology.md#L47-L55)) | **Followed (Partial)** | Quantified French holidays (`-13.9%`), bridge days (`-8.1%`), August weeks, DST transitions, `day_of_week_effective` (`-51.6%` MAE), and Open-Meteo $\text{EWMA}_{24\text{h}}$ thermosensitivity. Zone A/B/C school-holiday weights deferred to Phase 2 (`SCRUM-20`). |
| **Hundman et al. (*NASA Telemanom*)** — Heavy-tail validation, EWMA smoothing, dynamic $\epsilon^*$ & pruning ([revue §2.5](revue-litterature.md#L89-L105), [method §2.4](eda-preprocessing-methodology.md#L56-L68)) | **Followed** | Proved heavy tails (excess kurtosis `7.16` for `MSTL`, $|e|_{99\%} > 3\sigma$) via Q-Q plots; evaluated `DynamicThresholdDetector(ewma_span=2)` on all 4 official + 4 candidate events. Synthetic DQ/anomaly injection benchmarks belong to Step 12 (`SCRUM-27`). |
| **LinkedIn (`Luminol`)** — NumPy/SciPy derivative & lagged cross-correlation ([revue §2.4](revue-litterature.md#L74-L86), [method §2.4](eda-preprocessing-methodology.md#L69-L71)) | **Followed** | Reimplemented $\Delta R_t$ lagged cross-correlation ($\pm 2\text{ h}$) against 6 generation/exchange series in NumPy/SciPy; Level 2 regional alert deduplication deferred to `correlator.py`. |

---

## 6. Parameterization Handoff Table (for Phase 2 & P2 Modeling)

| Parameter / Rule | Recommended Value | Empirical Evidence | Literature Basis |
| :--- | :--- | :--- | :--- |
| **Unified Modeling Cadence (Q1)** | `30min` (`:00`, `:30` UTC) | Native cadence of `consommation` in `cons-def`; avoids 50% artificial interpolation. | [revue §2.1–2.2](revue-litterature.md#L31-L55) |
| **MSTL & Weekly Lag Periods** | `season_lengths = [48, 336]`, `weekly_lag_steps = 336` | Confirmed by FFT/ACF peaks at lags `48` (24h, `0.933`) and `336` (7d, `0.903`). | Hyndman (*FPP3*) & Nixtla `StatsForecast` |
| **EWMA Smoothing Span** | `ewma_span = 2` (at `30min` = 1 h) | Preserves 1-hour smoothing horizon from `configs/default.yaml` (`4 * 15min`). | Hundman et al. (*NASA Telemanom*) |
| **Data Quality & `"ND"` Coercion** | `pd.to_numeric(..., errors="coerce")`, `max_frozen_steps = 4` | Handles `17,568` `"ND"` entries in `gaz_cogen` and `28` in `ech_comm_allemagne_belgique`; `0` false frozen triggers. | Evidently AI (*Data Drift in ML*) |
| **Box-Cox Variance Transform** | Optional $\lambda \approx 0.2$ (Guerrero `0.19`) | Mild heteroscedasticity ($r = 0.368$); beneficial for parametric intervals, optional for Telemanom. | Hyndman & Athanasopoulos (*FPP3*, Chap. 3) |
| **Weather Features** | $\text{EWMA}_{24\text{h}}(T_{\text{FR}})$, $T_{\text{heat}} = 15.1^\circ\text{C}$, $T_{\text{cool}} = 21.7^\circ\text{C}$ | Improves $R^2$ from `0.825` to `0.840` (`-197 MW` RMSE) via thermal inertia; detects post-2022 Concept Drift (`-1,682 MW` base load). | Evidently AI + [method Step 4](eda-preprocessing-methodology.md#L115-L117) |
| **Calendar Remapping** | `day_of_week_effective` (holidays → Sun, bridges → Sat) | Reduces special-day $J-7$ baseline MAE by **`51.6%`** (`5,696 → 2,760 MW`). | Taylor & Letham (`Prophet` principles) |

---

## 7. References

1. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice (3rd ed.)*, Chapter 3: Time series decomposition. [otexts.com/fpp3](https://otexts.com/fpp3/decomposition.html)
2. Nixtla. *StatsForecast — Anomaly Detection Tutorial*. [nixtlaverse.nixtla.io](https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/anomalydetection.html)
3. Taylor, S. J., & Letham, B. (2018). *Forecasting at scale* (`Prophet`). [github.com/facebook/prophet](https://github.com/facebook/prophet)
4. LinkedIn. *Luminol: Anomaly Detection and Correlation Library*. [github.com/linkedin/luminol](https://github.com/linkedin/luminol)
5. Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (KDD 2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (`NASA Telemanom`). [arXiv:1802.04431](https://arxiv.org/abs/1802.04431)
6. Evidently AI. *What is data drift in ML, and how to detect and handle it*. [evidentlyai.com/ml-in-production/data-drift](https://www.evidentlyai.com/ml-in-production/data-drift)
