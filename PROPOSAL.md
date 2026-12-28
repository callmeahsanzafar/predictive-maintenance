# Final Year Project Proposal

## Title

**Predictive Maintenance of Industrial Machines Using Sensor Time-Series
Machine Learning with Leakage-Free Machine-Level Evaluation**

Department of Computer Science / Artificial Intelligence — BS AI, 8th Semester

## Abstract

Unplanned equipment failure causes costly downtime, while calendar-based
maintenance replaces healthy components and still misses sudden failures.
This project develops a predictive-maintenance pipeline that estimates the
risk of machine failure within the next 24 hours from hourly sensor
readings (temperature, vibration, pressure, RPM, current, humidity). Because
real labelled failure data is scarce and access-restricted, the development
phase uses a documented synthetic fleet simulator — per-machine operating
points, variable-strength degradation ramps, benign transients, and
explicit failure labels — with all data and results labelled synthetic. The
contribution is methodological correctness: past-only rolling/trend/
baseline-deviation features, train/validation/test splits by whole machine
(never by row, which leaks machine baselines), an alarm threshold chosen on
validation machines and frozen before testing, class-weighted logistic
regression implemented in NumPy, and evaluation by precision/recall/F1/
ROC-AUC against an interpretable rule baseline. On the held-out synthetic
test machines the model achieves F1 = 0.809 (precision 1.000, recall 0.680,
ROC-AUC 0.999), with seed-sensitivity analysis reported honestly, including
a seed where the rule baseline wins. The pipeline, dashboard, and evaluation
protocol are designed to transfer unchanged to real plant data.

## Objectives

1. Build a documented synthetic sensor-data generator that reproduces key
   properties of real fleets (per-machine baselines, daily cycles,
   degradation ramps of variable strength, benign transients, rare
   failures) and labels its output as synthetic.
2. Engineer leakage-free time-series features (rolling mean/std, trend
   slope, deviation from each machine's own baseline) using past data only.
3. Implement and train a class-weighted logistic-regression model in NumPy,
   with standardisation and L2 regularisation, without depending on
   scikit-learn.
4. Evaluate with a machine-level hold-out protocol: validation machines for
   threshold selection, test machines touched once, precision/recall/F1/
   ROC-AUC/confusion matrix, and comparison against a rule baseline.
5. Produce an offline HTML dashboard (risk-over-time and sensor charts,
   metrics, strongest features) and machine-readable metrics.
6. Document limitations, seed sensitivity, and the path to real-data
   validation (lead time, cost-sensitive thresholds, drift monitoring).

## Scope

**In scope:** hourly tabular sensor data; binary 24-hour failure-warning
prediction; synthetic data generation; feature engineering; NumPy logistic
regression; machine-level evaluation; HTML dashboard; full documentation.

**Out of scope (future scope):** real plant data collection and sensor
hardware; remaining-useful-life regression; deep sequence models;
streaming deployment and CMMS integration; safety-critical control actions
(the system advises maintenance staff; it never actuates machinery).

**Assumptions and limitations:** synthetic degradation is smoother and more
separable than real failure physics, so synthetic metrics overstate field
performance; only three test machines means high metric variance; the model
assumes sensors are present and calibrated, with missing-data handling
identified as required future work.

## Methodology

1. **Problem framing** — define the prediction target (failure within 24 h),
   the alarm decision, and the costs of false alarms vs missed failures.
2. **Synthetic data generation** — simulate 20 machines × 720 hours with
   per-machine operating points, ~70% failing after a variable-strength
   72-hour degradation ramp, benign transients, and fixed-seed
   reproducibility; label all artefacts synthetic.
3. **Feature engineering** — per-sensor rolling mean/std (6 h, 24 h), 6 h
   slope, and deviation from the machine's own 72-hour baseline; exclude
   the baseline period from examples; audit for leakage (including removing
   a spurious time-of-day feature found among the top weights).
4. **Modelling** — standardisation, class weighting for imbalance,
   L2-regularised logistic regression by gradient descent in NumPy.
5. **Evaluation protocol** — split by machine (train 0–13, validation
   14–16, test 17–19); choose the alarm threshold by validation F1 and
   freeze it; report precision/recall/F1/ROC-AUC/confusion on test machines
   plus a vibration-threshold rule baseline; repeat across seeds to expose
   variance.
6. **Dashboard and reporting** — self-contained HTML with inline SVG charts
   and a metrics JSON; honest-limits statements in every output.
7. **Documentation** — README and final report separating synthetic results
   from real-world claims, with a real-data validation plan.

## Timeline (16 weeks)

| Weeks | Milestone |
|---|---|
| 1–2 | Literature review (predictive maintenance, C-MAPSS/AI4I benchmarks); problem framing |
| 3–4 | Synthetic fleet simulator with degradation and transients |
| 5–6 | Feature engineering; leakage audit |
| 7–8 | NumPy logistic regression; class weighting; training |
| 9 | Machine-level split protocol; validation threshold selection |
| 10 | Evaluation vs rule baseline; seed-sensitivity analysis |
| 11 | HTML dashboard and metrics reporting |
| 12–13 | Failure analysis; limitations; real-data validation plan |
| 14–15 | Final report and presentation preparation |
| 16 | Viva / defence; submission |

## Expected Outcomes

- A complete, offline, reproducible predictive-maintenance pipeline
  (generation → features → model → evaluation → dashboard) requiring only
  NumPy.
- Synthetic-benchmark results under a leakage-free protocol (seed 7:
  precision 1.000, recall 0.680, F1 0.809, ROC-AUC 0.999 on held-out
  machines; rule baseline F1 0.788), reported strictly as synthetic-data
  methodology demonstration with seed variance disclosed.
- An interpretable feature ranking consistent with degradation physics
  (vibration/pressure/temperature deviations).
- A documented path to real deployment: real labelled data, lead-time and
  cost-sensitive evaluation, stronger models, drift monitoring, and
  maintenance-workflow integration.
