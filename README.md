# 🏭 Machine Failure Early Warning System

A machine learning classifier that warns when a milling machine is likely to fail, explains each warning with SHAP, and runs as a Streamlit web app.

**Live app:**(https://machine-failure-prediction-system-e6fukufbvexzmqbtae4dq3.streamlit.app/)

---

## 1. Problem and objectives

Unplanned machine failures stop production, damage equipment and raise maintenance costs. Failures usually come from **combinations** of operating conditions, for example high torque with a worn tool, or poor heat dissipation at low speed. These are hard to watch with single fixed thresholds, so a classifier is trained to learn them from historical records.

- **Intended users:** maintenance technicians, machine operators and maintenance planners.
- **How the app is used:** a technician enters the current readings of a machine and gets three things back:
  - a failure warning;
  - a risk score;
  - the measurements that drove the result.

  The technician uses this to prioritise inspections and tool changes. A maintenance expert makes the final decision.
- **Task:** supervised binary classification of `Machine failure` (0 = no failure, 1 = failure). The data is imbalanced, with about 3.3 % failures.
- **Inputs:** product type (L/M/H), air temperature (K), process temperature (K), rotational speed (rpm), torque (Nm), tool wear (min).
- **Expected output:** a failure / no-failure decision, a risk score and a SHAP explanation.

### Success criteria (untouched test set)

| Metric (failure class) | Target | Result | Met |
|---|---|---|---|
| Recall | ≥ 0.70 | **0.864** | ✅ |
| Precision | ≥ 0.70 | **0.950** | ✅ |
| F1 | ≥ 0.75 | **0.905** | ✅ |
| PR-AUC | ≥ 0.75 | **0.933** | ✅ |

Accuracy (0.994) is reported but not used for selection: predicting "no failure" for every machine already gives about 96.7 %.

---

## 2. Dataset provenance

| | |
|---|---|
| Name | AI4I 2020 Predictive Maintenance Dataset |
| Source | UCI Machine Learning Repository, ID 601 (loaded with `ucimlrepo`) |
| Citation | Matzka, S. (2020). https://doi.org/10.24432/C5HS5C |
| License | CC BY 4.0 |
| Size | 10,000 records, 6 inputs, 1 target and 5 failure-mode flags |
| Collection | **Synthetic**, generated to reflect real predictive-maintenance behaviour |

The target is 1 when at least one of five failure modes occurs:
- **TWF** (tool wear): the tool fails at a random wear time between 200 and 240 min.
- **HDF** (heat dissipation): temperature difference < 8.6 K and speed < 1380 rpm.
- **PWF** (power): power < 3500 W or > 9000 W.
- **OSF** (overstrain): tool wear × torque above 11,000 / 12,000 / 13,000 min·Nm for L / M / H.
- **RNF** (random): 0.1 % chance, unrelated to the inputs.

**Limitations of the data:**
- synthetic and rule-based;
- one machine type;
- no time order and no machine identity;
- random failures are unpredictable by design.

---

## 3. Repository structure

```
├── app.py                          Streamlit application
├── features.py                     Feature engineering used by the notebook and the app
├── Machine_Failure_Early_Warning.ipynb   Full workflow with outputs (EDA → model → XAI)
├── machine_failure_artifacts/
│   ├── machine_failure_pipeline.joblib   Fitted pipeline (features + preprocessing + model)
│   ├── shap_background.npy               100 transformed training rows for SHAP
│   └── model_metadata.json               Schema, training ranges, metrics, versions
├── requirements.txt                Pinned app dependencies
└── requirements-notebook.txt       Extra dependencies to re-run the notebook
```

---

## 4. Workflow summary

### 4.1 Data cleaning
| Check | Result | Decision |
|---|---|---|
| Missing values | 0 | Imputers kept in the pipeline for robustness |
| Duplicate rows | 0 | Nothing to drop |
| Identifiers (`UDI`, `Product ID`) | Not predictive | Dropped if present |
| Invalid values (negative values, process temp ≤ air temp, unknown type) | 0 | — |
| **Label conflicts** | 9 failures without a failure mode; 18 `RNF` flags with no failure | **27 rows removed** (misleading labels) |
| Failure-mode columns | Built from the target | **Removed (target leakage)** |
| Outliers (IQR / z-score) | Speed: 418, torque: 70 | **Kept.** Plausible values, and torque outliers fail 88.6 % of the time |

Rows: 10,000 → 9,973. Failure rate: 3.39 % → 3.31 %.

### 4.2 EDA findings
1. **Strong imbalance** (3.3 % failures). We use stratified splits and failure-class metrics.
2. **Failures depend on combinations, not single features.** Every feature has |r| ≤ 0.19 with the target, but three combined regions fail 100 % of the time:
   - power outside 3.5–9 kW;
   - temperature difference < 8.6 K at speed < 1380 rpm;
   - wear × torque above the type limit.

   Outside them only 1 of 8,967 records fails. This motivated the engineered features.
3. **Torque and tool wear separate the classes best.** Failure medians are 53.9 vs 39.8 Nm and 167 vs 107 min.
4. **Strongly correlated pairs:** speed vs torque (r = −0.88) and air vs process temperature (r = +0.88). The VIF is only about 4.3, so nothing was removed.
5. **Type L fails most** (3.9 % vs 2.0 % for H). Type H has only 20 failures, which is a generalisation risk.
6. **Tool-wear failures are only partly predictable.** Wear ≥ 200 min fails just 15 % of the time.

### 4.3 Preprocessing and feature engineering
- Stratified 80 / 20 train/test split. A random split is appropriate because the data has no time order or machine identity.
- One scikit-learn `Pipeline`:
  1. feature engineering;
  2. median / most-frequent imputation;
  3. `StandardScaler`;
  4. `OneHotEncoder(handle_unknown="ignore")`;
  5. the model.

  Every learned step is fitted on training data only.
- New features (in `features.py`):

| Feature | Formula | Reason |
|---|---|---|
| `Temp_diff` | process temp − air temp | Heat-dissipation failures |
| `Power` | torque × speed × 2π / 60 (W) | Power failures |
| `Wear_x_Torque` | tool wear × torque | Overstrain failures |

- **With vs without new features (5-fold CV F1):**

| Model | Raw only | Raw + engineered |
|---|---|---|
| Logistic Regression | 0.304 | 0.363 |
| Random Forest | 0.650 | **0.890** |
| HistGradientBoosting | 0.762 | 0.876 |

- **Class imbalance:** `class_weight` (`None` / `"balanced"`) is a tuned hyperparameter, applied only inside the training folds. No oversampling was used, so nothing leaks into validation.

### 4.4 Models: default vs tuned (5-fold stratified CV on training data)
- **Logistic Regression:** linear baseline.
- **Random Forest:** bagged trees that capture thresholds and interactions.
- **HistGradientBoosting:** boosted trees, strong on tabular data.

| Model | Version | CV F1 (± std) | CV Recall | CV Precision | CV PR-AUC | Complexity | Size |
|---|---|---|---|---|---|---|---|
| **Random Forest** | **Default** | **0.890 ± 0.027** | 0.830 | 0.964 | 0.914 | 100 trees, 17,272 nodes | 1.4 MB |
| HistGradientBoosting | Default | 0.876 ± 0.025 | 0.826 | 0.933 | 0.917 | 100 iterations, 3,098 leaves | 0.37 MB |
| HistGradientBoosting | Tuned | 0.876 ± 0.025 | 0.826 | 0.933 | 0.917 | same as default | 0.37 MB |
| Random Forest | Tuned | 0.875 ± 0.030 | 0.822 | 0.940 | 0.920 | 350 trees, 42,176 nodes | 3.4 MB |
| Logistic Regression | Tuned | 0.395 ± 0.062 | 0.276 | 0.703 | 0.493 | 12 coefficients | 4 KB |
| Logistic Regression | Default | 0.363 ± 0.052 | 0.242 | 0.735 | 0.500 | 12 coefficients | 4 KB |

Tuning was done with `RandomizedSearchCV` (12 candidates per model, F1 scoring, training data only):
- it helped Logistic Regression;
- it returned the defaults for HistGradientBoosting;
- it found nothing better than the default Random Forest.

**Selected: Random Forest (default)**, by the rule fixed in advance (highest CV F1, then recall). HistGradientBoosting is within one standard deviation and would be an equally valid, smaller alternative.

### 4.5 Test evaluation (used once)
| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|
| 0.994 | 0.950 | 0.864 | 0.905 | 0.987 | 0.933 | 0.0056 |

Confusion matrix: 1,926 TN, 3 FP, **9 FN**, 57 TP.

### 4.6 Error analysis
- **Recall by failure mode:**
  - power 16/16;
  - overstrain 21/21;
  - heat dissipation 23/25;
  - **tool wear 0/7**.
- **Tool-wear misses:** TWF happens at a random time within 200–240 min of wear. The inputs cannot tell when the tool will break, so these failures are a data limit. Mitigation: a rule-based tool replacement at 200 min, plus vibration or current sensors.
- **The other 2 misses and all 3 false alarms** sit on the heat-dissipation boundary (temperature difference 8.6–8.8 K at low speed), with scores between 0.38 and 0.60.
- **Threshold trade-off** (out-of-fold, training data): at 0.3, recall is 0.87 and precision 0.86; at 0.5, recall is 0.83 and precision 0.95. The app keeps 0.5.

### 4.7 Reliability
- The scores rank risk well (Brier 0.0056 against 0.032 for a base-rate guess).
- They are **not calibrated in the middle range**: records scored 0.1–0.3 failed only 4.8 % of the time, and records scored 0.3–0.5 failed 27.8 %.
- The app therefore shows a **risk score** clearly labelled as not a probability.

### 4.8 Explainable AI (SHAP)
- **Global:** the most influential features are wear × torque, power, temperature difference and rotational speed.
  - High wear × torque, very low or very high power, a small temperature difference and low speed all raise the risk.
  - This matches the physical failure mechanisms of the dataset.
- **Local:** the notebook explains a detected overstrain failure, a missed heat-dissipation failure and a normal machine. The app explains every prediction.
- **Limits:**
  - SHAP shows how the model uses features, not causation;
  - correlated features share credit;
  - Type H has few failures;
  - the synthetic rules make the explanations cleaner than real data would.

---

## 5. Streamlit application

- Loads the complete fitted pipeline, so it uses the same feature schema as training. The app checks this at start-up and stops with a clear message on a mismatch.
- **Input validation:**
  - required fields (product type must be selected);
  - allowed categories (L / M / H);
  - numeric ranges;
  - **process temperature must be above air temperature**;
  - a warning when any input or the temperature difference is outside the training range.
- Clear error messages instead of crashes if the model or SHAP fails.
- **Output:**
  - warning or no-warning;
  - **failure risk score (0–1), explicitly not a calibrated probability**;
  - SHAP bar chart and table;
  - a plain-language summary of the top factors.

---

## 6. Run locally

Requires **Python 3.12 or 3.13** (tested with 3.12). Python 3.11 and older, or 3.14, will fail to install the pinned packages. Works on Windows, macOS and Linux.

```bash
git clone https://github.com/saraaakhaled/Machine-Failure-Early-Warning.git
cd Machine-Failure-Early-Warning/Machine-Failure-Early-Warning   # the app lives in this sub-folder
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

### Re-train the model

```bash
pip install -r requirements-notebook.txt
jupyter notebook Machine_Failure_Early_Warning.ipynb
```

Run all cells. The notebook downloads the data from UCI and overwrites `machine_failure_artifacts/`. Keep `scikit-learn==1.6.1`; the app must use the same version that saved the model.

---

## 7. Limitations and next steps

1. The training data is synthetic. Real factories have different machines, sensors, failure rates and maintenance practices.
2. There is no time order, so the model does not show how early a failure can be predicted.
3. Random tool-wear failures cannot be predicted from these inputs.
4. Sensor drift, missing sensors and new operating conditions can reduce performance.
5. Before real use:
   - train on real historical sensor and maintenance data;
   - validate on time-separated data and unseen machines;
   - calibrate the scores;
   - monitor drift;
   - keep a maintenance expert in the loop.
