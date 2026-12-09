# Breast Cancer Classification (Set A)

Classify breast-tissue measurements as **malignant (0)** or **benign (1)** from 30
numerical features, using a reproducible, leakage-safe scikit-learn workflow:
EDA → stratified split → 5-fold cross-validation → cost-based model selection →
single held-out test evaluation → serialized inference pipeline (`predict.py`) with
an optional FastAPI endpoint.

> ⚠️ **Disclaimer:** This is an **educational exercise, not a clinically validated
> diagnosis tool.** Do not use it for real medical decisions. The data is a single
> public research dataset and the model is not clinically calibrated.

---

## 1. System requirements

| Item | Requirement |
|---|---|
| Python | 3.10 or later (developed and tested on 3.13.3) |
| OS | OS-independent (developed on Windows 11; no OS-specific code) |
| Hardware | CPU only — no GPU required |
| Runtime | `train.py` ≈ 10–20 s; `predict.py` < 2 s (both on a laptop CPU) |
| Libraries | Standard open-source only (numpy, pandas, scikit-learn, matplotlib, seaborn, joblib; fastapi/uvicorn/pydantic for the optional API) |

**Exact versions this project was tested with** (these produced the included
`models/model.joblib`):

```
python 3.13.3
numpy 2.3.1
pandas 2.3.1
scikit-learn 1.7.1
matplotlib 3.10.3
seaborn 0.13.2
joblib 1.5.1
tabulate 0.10.0
fastapi 0.115.0
uvicorn 0.30.6
pydantic 2.13.4
```

> **Version coupling:** a `joblib` model is tied to the scikit-learn version that
> saved it. **If your scikit-learn version differs from the one above, re-run
> `python train.py`** to regenerate `models/model.joblib` in your environment.
> The code itself is version-robust — it was also validated on a fresh virtual
> environment with the latest stack (scikit-learn 1.9.1 / pandas 3.1.2 / numpy
> 2.5.5) and produced identical metrics.

---

## 2. Dependency installation

Create a virtual environment and install the pinned (lower-bound) requirements.

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS (bash):**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Exact commands to run

**Train** (runs every task and regenerates all artifacts in `models/` and `outputs/`):
```bash
python train.py
```

**Predict** — 30 ordered values as positional CLI arguments (comma **or** space separated):
```bash
python predict.py 17.99 10.38 122.8 1001.0 0.1184 0.2776 0.3001 0.1471 0.2419 0.07871 \
  1.095 0.9053 8.589 153.4 0.006399 0.04904 0.05373 0.01587 0.03003 0.006193 \
  25.38 17.33 184.6 2019.0 0.1622 0.6656 0.7119 0.2654 0.4601 0.1189
```

**Predict** — from a file (comma, space or newline separated):
```bash
python predict.py --file examples/example_input_malignant.txt
python predict.py --file examples/example_input_benign.txt
python predict.py --file examples/example_input_borderline.txt   # P(malignant) ≈ 0.47
```

**Choosing the operating threshold** — `predict.py` classifies as malignant when
`P(malignant) ≥ threshold`. The shipped default is **0.50** (read from
`model_metadata.json`); `--threshold` overrides it to demonstrate the recall /
false-alarm trade-off (see §10). The borderline example flips class accordingly:
```bash
python predict.py --file examples/example_input_borderline.txt                 # -> benign (thr 0.50)
python predict.py --file examples/example_input_borderline.txt --threshold 0.09 # -> malignant (cost-optimal thr)
```

**Sample output:**
```json
{
  "predicted_class": 0,
  "label": "malignant",
  "probabilities": {
    "malignant": 1.0,
    "benign": 0.0
  },
  "threshold_used": 0.5,
  "threshold_source": "model_metadata.json (operating_threshold)",
  "disclaimer": "Educational model only -- NOT a clinical diagnosis. Do not use for real medical decisions."
}
```

**Invalid input** → a clear message on `stderr` and a non-zero exit code (never a
traceback), e.g.:
```
Input error: Non-numeric value at position 3 (feature 'mean perimeter'): cannot interpret 'abc' as a number.
```

**Run the tests** (28 unit tests covering input validation + a model round-trip):
```bash
pip install pytest
pytest -q
```

---

## 4. Dataset source

- **Provider:** scikit-learn — `sklearn.datasets.load_breast_cancer()`
- **Official page:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- **Shape:** 569 samples × 30 numerical features, 2 classes.
- **Label encoding (kept as-is, not flipped):** `0 = malignant`, `1 = benign`.
  The 30 features are image-derived measurements (mean / standard-error / "worst"
  of radius, texture, perimeter, area, smoothness, compactness, concavity,
  concave points, symmetry, fractal dimension).

---

## 5. Project structure

```
breast_cancer_classification/
├── train.py                 # Tasks 1–5 + threshold sweep: EDA, split, CV, eval, serialization
├── predict.py               # Task 5: CLI inference with input validation
├── bc_utils.py              # shared constants (feature order, class map, seed, costs) + validate_features()
├── api.py                   # OPTIONAL BONUS: FastAPI /predict + /health
├── requirements.txt
├── README.md
├── MODEL_CARD.md            # auto-generated by train.py: intended use, metrics, risks, limits
├── conftest.py              # puts the project root on sys.path for pytest
├── tests/
│   └── test_validation.py   # 28 unit tests: input validation + model round-trip
├── examples/
│   ├── example_input_malignant.txt   # 30 comma-separated values (one real row)
│   ├── example_input_benign.txt
│   ├── example_input_borderline.txt  # a near-0.5 row: the interesting case to run live
│   └── example_input.json            # {"features": [30 numbers]}
├── models/
│   ├── model.joblib                  # full preprocessing + classifier Pipeline
│   └── model_metadata.json           # feature order, class map, chosen model, versions, metrics
└── outputs/
    ├── eda_report.md
    ├── figures/
    │   ├── class_distribution.png
    │   ├── correlation_heatmap.png
    │   ├── top5_feature_distributions.png
    │   ├── cv_model_comparison.png
    │   ├── confusion_matrix_test.png
    │   └── recall_vs_false_alarm_tradeoff.png
    ├── cv_results.csv                # mean ± std per model per metric
    ├── test_metrics.json
    ├── classification_report.txt
    ├── test_misclassifications.csv   # every wrong test prediction + its probabilities
    └── threshold_sweep.csv           # recall vs false-alarm trade-off (out-of-fold)
```

---

## 6. EDA summary (Task 1)

Full detail in [`outputs/eda_report.md`](outputs/eda_report.md).

- **Dimensions:** 569 rows × 30 features (+ `target` + readable `diagnosis`).
- **Missing values:** **0** (dataset is complete).
- **Duplicate rows:** **0 duplicates found, no action needed.** (The code still
  drops duplicates with `keep="first"` *before* the split if any are present, so the
  same sample can never land in both train and test.)
- **Class balance:** 212 malignant (37.26%) / 357 benign (62.74%).

**Five informative features** (ranked by |Pearson correlation| with the target, on
the **training split only**, cross-checked with ANOVA F-score — used for
interpretation only; all 30 features are fed to the models):

| rank | feature | \|corr\| | ANOVA F |
|---|---|---|---|
| 1 | worst concave points | 0.798 | 795.2 |
| 2 | worst perimeter | 0.783 | 719.6 |
| 3 | mean concave points | 0.780 | 703.4 |
| 4 | worst radius | 0.776 | 687.4 |
| 5 | mean perimeter | 0.745 | 565.5 |

**Two observations supported by the data:**

1. **Class imbalance makes accuracy misleading.** 212 malignant (37.3%) vs 357
   benign (62.7%). A trivial "always benign" model already scores **~63%**
   accuracy, so a high accuracy number can look good for the wrong reason.
2. **The top feature separates the classes.** For `worst concave points`, the
   malignant-class mean is **0.183** vs **0.073** for benign (training split) —
   malignant tumours have larger, more irregular values. (A third supporting fact:
   strong multicollinearity — `mean radius` correlates with `mean perimeter` at
   **r = 0.998** and with `mean area` at **r = 0.987**, which matters for
   interpreting linear coefficients but not for the Random Forest.)

**Figures:**

![Class distribution](outputs/figures/class_distribution.png)
![Correlation heatmap](outputs/figures/correlation_heatmap.png)
![Top-5 feature distributions](outputs/figures/top5_feature_distributions.png)

---

## 7. Preprocessing & split (Task 2)

- **80/20 stratified split**, `random_state=42` → train **455** (170 malignant /
  285 benign), test **114** (42 malignant / 72 benign). Stratification holds: both
  sets keep the ~37/63 ratio.
- **Scaling:** `StandardScaler` is applied **inside the Pipeline** for Logistic
  Regression (which needs standardized inputs). The Random Forest gets **no**
  scaler — tree splits are scale-invariant.
- **Leakage safety:** every transformation lives inside a scikit-learn `Pipeline`,
  so inside cross-validation the scaler is refit on each training fold only and
  never sees validation/test data. The test set is created once and then untouched
  until the single Task-4 evaluation. `scaler.fit` is never called on the full data.

---

## 8. Cross-validation results & selection logic (Task 3)

5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the **training data
only**. Mean ± std (full table in [`outputs/cv_results.csv`](outputs/cv_results.csv)):

| model | accuracy | ROC-AUC | recall (malignant) | precision (malignant) | F1 (malignant) |
|---|---|---|---|---|---|
| DummyClassifier (most_frequent) | 0.6264 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| **LogisticRegression** | **0.9780 ± 0.0098** | **0.9959 ± 0.0050** | **0.9647 ± 0.0288** | **0.9770 ± 0.0214** | **0.9703 ± 0.0135** |
| RandomForest (n=300) | 0.9648 ± 0.0176 | 0.9904 ± 0.0072 | 0.9588 ± 0.0353 | 0.9498 ± 0.0401 | 0.9533 ± 0.0227 |

**Selection logic (decided before the test set is touched):**

- **Primary criterion — lowest expected error cost** on out-of-fold training
  predictions (`cross_val_predict`), where a **false negative (malignant predicted
  benign) costs 10** and a **false positive (benign predicted malignant) costs 1**.
  These 10:1 costs are an explicit, documented assumption.
- **Tie-breakers:** higher mean CV malignant recall → higher mean CV ROC-AUC →
  simpler / more interpretable model.
- **Both ML models must beat the dummy baseline.**

Out-of-fold cost (training):

| model | false negatives ×10 | false positives ×1 | **total cost** |
|---|---|---|---|
| DummyClassifier | 170 | 0 | **1700** |
| **LogisticRegression** | 6 | 4 | **64** ✅ |
| RandomForest | 7 | 9 | **79** |

Both ML models beat the dummy (1700). **Logistic Regression is selected** (lowest
cost 64) — it also happens to lead on malignant recall, ROC-AUC, and is the simpler,
more interpretable model.

![CV model comparison](outputs/figures/cv_model_comparison.png)

---

## 9. Final test metrics (Task 4)

The selected pipeline was refit on the full training set and evaluated **once** on
the 114-sample held-out test set. Full report in
[`outputs/test_metrics.json`](outputs/test_metrics.json) and
[`outputs/classification_report.txt`](outputs/classification_report.txt).

| metric | malignant (0) | benign (1) | macro avg |
|---|---|---|---|
| precision | 0.9762 | 0.9861 | 0.9812 |
| recall | 0.9762 | 0.9861 | 0.9812 |
| F1 | 0.9762 | 0.9861 | 0.9812 |
| support | 42 | 72 | 114 |

- **Overall accuracy: 0.9825** — vs **dummy baseline accuracy 0.6316** for context.
- **Averaging:** per-class values above are from `classification_report`; the
  **macro average** (unweighted mean of both classes) is **0.9812** for
  precision/recall/F1. The weighted average equals **0.9825**.
- **Uncertainty (why this matters on 114 samples):** a single accuracy number is
  fragile on a small test set, so we bootstrap it (2000 resamples, seeded).
  **Accuracy = 0.9825 (95% CI 0.9561–1.0000)** and **malignant recall = 0.9762
  (95% CI 0.9210–1.0000)**. The wide recall interval is the honest message: with
  only 42 malignant test cases, "97.6% recall" could plausibly be ~92%, which is
  exactly why we do not over-claim and why error cost, not a point estimate,
  drives the decision.

**Confusion matrix** (rows = Actual, columns = Predicted):

|                | Pred malignant (0) | Pred benign (1) |
|----------------|:---:|:---:|
| **Actual malignant (0)** | 41 (TP) | 1 (FN) |
| **Actual benign (1)**    | 1 (FP)  | 71 (TN) |

![Confusion matrix](outputs/figures/confusion_matrix_test.png)

**Explicit malignant-class (label 0) recall:**

```
malignant recall = TP_0 / (TP_0 + FN_0) = 41 / (41 + 1) = 0.9762
```

**Malignant cases predicted benign (dangerous false negatives): 1.**

**Model chosen by error cost, not accuracy** — test-set cost per model, reported for
transparency only (the choice was already made on training data; we did **not**
re-select on test results):

| model | false negatives | false positives | test cost (10:1) |
|---|---|---|---|
| DummyClassifier | 42 | 0 | 420 |
| **LogisticRegression** | 1 | 1 | **11** |
| RandomForest | 3 | 3 | 33 |

### Error analysis

All misclassifications are saved to
[`outputs/test_misclassifications.csv`](outputs/test_misclassifications.csv). There
are **2** on the test set:

| dataset index | true | predicted | P(malignant) | P(benign) |
|---|---|---|---|---|
| 541 | benign | malignant | 0.6341 | 0.3659 |
| 73 | malignant | benign | 0.0913 | 0.9087 |

**Explaining one misclassification (the dangerous one):** sample **#73** is a true
malignant case the model called benign with P(malignant) = 0.09. Its values sit in
the overlap region between the classes: its `worst concave points` is 0.138 and
`mean concave points` is 0.051 — elevated, but its size features (`worst
perimeter` 110.3, `worst radius` 16.57) are close to the benign range, so the
linear model's weighted sum lands on the benign side. This is exactly the kind of
borderline case that motivates lowering the decision threshold in a screening
setting (see §10).

---

## 10. Why high accuracy can be unsafe + special reasoning answer

### Why a high overall accuracy may still be unsafe for clinical screening

- **Class imbalance:** a trivial "always benign" model already reaches **~63%**
  accuracy, so a high number can be unimpressive in disguise.
- **Unequal error costs:** a missed cancer (false negative) is far more harmful than
  a false alarm, but accuracy weights both errors equally.
- **Accuracy hides the false-negative count:** even at 98.25% accuracy, this model
  still predicted **1 malignant case as benign** — a single accuracy number hides
  that.
- **Small test set (114 samples):** each error moves the metrics by ~0.9 points, so
  a single-number accuracy is statistically fragile.

### Special reasoning: *does optimizing for malignant recall increase benign false alarms, and how would you monitor the trade-off?*

**Yes.** Catching more malignant cases means lowering the decision threshold on
P(malignant), which flags more benign patients as malignant. Quantified on the
**out-of-fold training probabilities** (not the test set), sweeping the threshold:

| threshold on P(malignant) | malignant recall | benign false-alarm rate | # false alarms | # missed malignant | expected cost (10:1) |
|---|---|---|---|---|---|
| 0.05 | 0.9941 | 0.1298 | 37 | 1 | 47 |
| 0.15 | 0.9882 | 0.0772 | 22 | 2 | 42 |
| 0.30 | 0.9824 | 0.0351 | 10 | 3 | 40 |
| **0.50 (default)** | **0.9647** | **0.0140** | **4** | **6** | **64** |
| 0.65 | 0.9294 | 0.0035 | 1 | 12 | 121 |
| 0.75 | 0.8941 | 0.0000 | 0 | 18 | 180 |
| 0.90 | 0.8765 | 0.0000 | 0 | 21 | 210 |

*(coarse 0.05 grid shown for readability; full CSV in [`outputs/threshold_sweep.csv`](outputs/threshold_sweep.csv))*

Reading the curve: moving the threshold from 0.50 down to 0.05 lifts malignant
recall from 0.965 to 0.994 but raises the benign false-alarm rate from 1.4% to
13.0% (4 → 37 benign patients flagged). The trade-off is real and monotonic.

**Closing the loop — the cost-optimal operating point.** The same 10:1 cost that
selected the *model* also defines the best *threshold*. Minimising expected cost on
the out-of-fold probabilities (fine 0.01 grid) gives an optimum at **t = 0.09**
(expected cost **36** vs **64** at the default 0.50) — well below 0.50, because a
missed cancer is 10× costlier than a false alarm. **This is computed and recorded
in `model_metadata.json`, but deliberately *not* shipped as the default:** t = 0.09
would flag ~9% of benign patients, which is a clinical acceptability decision, not
a number to set unilaterally. So the model ships at **0.50** and the operating point
is made explicit and configurable (`predict.py --threshold`) rather than buried. The
selected threshold is a documented, reversible operational choice — not a default we
forgot to question.

![Recall vs false-alarm trade-off](outputs/figures/recall_vs_false_alarm_tradeoff.png)

**How to monitor the trade-off in production:**

- Track, over time: **malignant recall**, **benign false-alarm rate**, the **absolute
  number of false negatives**, and the **alert volume** (how many patients get flagged).
- Agree a **minimum acceptable recall** with clinicians and a **cap on the false-alarm
  rate**; alert if either is breached.
- Re-compute the confusion matrix on **newly labelled data** at regular intervals,
  and watch for **data / feature drift** (input distributions shifting away from the
  training data).
- **Involve clinicians** in choosing the operating threshold — it is a clinical
  risk decision, not purely a statistical one.
- The saved model keeps the **default 0.50 threshold**; any shift would be a
  documented, deliberate operational change.

---

## 11. Decisions (and why)

| Decision | Choice | Rationale |
|---|---|---|
| ML classifiers | Logistic Regression + Random Forest | The PDF requires "both required ML classifiers" but does not name them in this copy. These are a strong linear + strong non-linear baseline; swap in others if the interviewer names different ones — the pipeline is unchanged. |
| Cost assumption | FN:FP = **10:1** | A missed cancer is far costlier than a false alarm; an explicit, documented assumption used for selection. |
| Selection metric | Lowest out-of-fold expected **cost**, not accuracy | Accuracy ignores the asymmetric cost of a missed cancer. |
| Metric averaging | per-class + **macro** average | Macro weights both classes equally, which matters under imbalance. |
| Duplicates | Checked; **0 found** (drop `keep="first"` *before* split if any) | Prevents the same row leaking across train/test. |
| Top-5 features | Computed on **training split only** | Keeps the test set unseen; used for interpretation only, not feature selection. |
| Decision threshold | **0.50 shipped; cost-optimal 0.09 computed & exposed** | Cost-optimal point (expected cost 36 vs 64) is recorded in metadata and selectable via `--threshold`, but 0.50 ships because shifting the operating point is a clinical decision (see §10). |
| Test-metric uncertainty | **Bootstrap 95% CIs** | On 114 samples a point estimate is fragile; CIs (2000 resamples) make the uncertainty explicit instead of over-claiming. |
| Scaling | Scaler **inside** the Pipeline, LR only | Leakage-safe; RF needs no scaling. |

---

## 12. Known limitations

- **Small, single-source dataset** (569 samples from one study) — **no external
  validation**; results may not generalize to other populations or scanners.
- **Not clinically calibrated** — the threshold and probabilities are not validated
  against clinical outcomes.
- **Features are precomputed** from digitized images (they are not raw images); this
  pipeline cannot run on new raw imaging without that feature-extraction step.
- **Version coupling** — `model.joblib` is tied to its scikit-learn version;
  retrain if yours differs.
- **Small test set (114)** — each error noticeably moves the metrics.
- **Not suitable for clinical use.** Educational demonstration only.

---

## 13. Optional bonus — FastAPI `/predict`

Loads the model once at startup; reuses the exact same `validate_features` rules as
the CLI, so invalid input returns **HTTP 422** with a clear message.

**Run:**
```bash
uvicorn api:app --reload
```
Interactive docs: **http://127.0.0.1:8000/docs**

**Health check:**
```bash
curl http://127.0.0.1:8000/health
```

**Predict (valid):**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/example_input.json
```
Response:
```json
{"predicted_class":0,"label":"malignant","probabilities":{"malignant":1.0,"benign":0.0},"disclaimer":"Educational model only -- NOT a clinical diagnosis. Do not use for real medical decisions."}
```

**Predict (invalid, e.g. 29 values)** → HTTP 422:
```json
{"detail":"Incorrect feature count: expected exactly 30 values, but received 29. ..."}
```

---

## 14. References & AI assistance disclosure

**References**
- scikit-learn `load_breast_cancer` documentation:
  https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- Original data: Breast Cancer Wisconsin (Diagnostic) Data Set, W. Wolberg,
  W. Street, O. Mangasarian — UCI Machine Learning Repository.
- scikit-learn model-persistence / version notes:
  https://scikit-learn.org/stable/model_persistence.html

**AI assistance disclosure**

An AI coding assistant (Claude) was used to help scaffold the project structure,
write boilerplate (plotting, argument parsing, docstrings) and draft this README.
All design decisions — the leakage-safe Pipeline/CV structure, the 10:1 cost-based
selection rule, the metric choices, and the threshold-sweep analysis — were
reviewed and are fully explainable by the author. Every metric in this README is
generated by `train.py` and copied from the files in `outputs/` (not hand-typed).
The dataset is scikit-learn's bundled public dataset; no personal, banking or
medical records are included.
