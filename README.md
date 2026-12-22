# Road Accident Severity Predictor – Traffic Police Dashboard

An end-to-end Machine Learning classification project and interactive **Streamlit** web dashboard that estimates whether a reported road accident is **Minor** or **Serious** to support time-critical ambulance dispatch decisions.

---

## Author & Academic Details

| Field | Details |
|---|---|
| **Name** | Ninad N. Deodhare |
| **Roll Number** | 150096725180 |
| **Institute** | ITM Kharghar (ITM Skills University) |
| **Batch / Year** | Sam Altman / 2025 – 29 |

---

## Problem Statement

When a road crash is reported to a Traffic Police control room, dispatchers have only seconds to decide between a **standard patrol response** and **immediate ambulance dispatch** using limited scene details.

Two practical challenges define this problem:
1. **Class Imbalance:** Most reported collisions are `Minor` (**67.57%**) while `Serious` crashes are the minority (**32.43%**). A naive model that predicts `Minor` for every case achieves ~68% accuracy while catching **0%** of severe crashes.
2. **Asymmetric Dispatch Cost:** A **False Negative** (predicting `Minor` for a `Serious` crash) delays life-saving trauma care, whereas a **False Positive** incurs only a manageable operational dispatch cost.

Therefore, this system prioritizes **Recall for the `Serious` class** using `class_weight="balanced"` rather than optimizing raw accuracy alone.

---

## Project Architecture & Workflow

```text
generate_data.py
   │  Generates 700 synthetic road accident records (logistic risk + Gaussian noise, seed=42)
   ▼
accidents_dataset.csv
   │  700 rows × 6 columns, 0 missing values (473 Minor / 227 Serious)
   ▼
accident_severity_model.ipynb
   │  • 80/20 stratified train/test split (560 train / 140 test)
   │  • ColumnTransformer: OneHotEncoder(handle_unknown="ignore") + numeric passthrough
   │  • DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)
   │  • Evaluation (Accuracy vs. Serious Recall) & Feature Importance ranking
   ▼
severity_pipeline.joblib
   │  Serialized Scikit-Learn Pipeline (preprocessor + classifier bundled together)
   ▼
app.py  (Streamlit Traffic Police Dashboard)
      Interactive inputs → predict_proba() → Serious Probability + Dispatch Alert (≥ 50%)
```

---

## Repository Contents

| File | Description |
|---|---|
| [`generate_data.py`](generate_data.py) | Reproducible synthetic data generator (`seed=42`) producing 700 realistic road accident records. |
| [`accidents_dataset.csv`](accidents_dataset.csv) | Generated dataset (`700` records, `5` features + `severity` label, zero missing values). |
| [`accident_severity_model.ipynb`](accident_severity_model.ipynb) | Executed 6-section Jupyter Notebook covering EDA, preprocessing, training, evaluation, top-2 risk conditions, and pipeline export. |
| [`severity_pipeline.joblib`](severity_pipeline.joblib) | Trained and serialized Scikit-Learn `Pipeline` ready for inference. |
| [`app.py`](app.py) | Traffic-police-themed Streamlit web dashboard for real-time severity prediction and dispatch triage. |
| [`requirements.txt`](requirements.txt) | Python dependencies (`pandas`, `numpy`, `scikit-learn`, `joblib`, `streamlit`, `jupyter`, `nbconvert`). |
| [`Road_Accident_Severity_Predictor_Report.pdf`](Road_Accident_Severity_Predictor_Report.pdf) | Full 7-page formatted academic project report with architecture diagrams, charts, and verification results. |

---

## Dataset Schema

| Column | Type | Values / Range |
|---|---|---|
| `speed_limit` | Integer | `30, 40, 50, 60, 80, 100, 120` km/h (conditioned on `road_type`) |
| `road_type` | Categorical | `Highway`, `Urban`, `Rural`, `Intersection` |
| `light_condition` | Categorical | `Daylight`, `Dark - Lit`, `Dark - Unlit` |
| `weather` | Categorical | `Clear`, `Rain`, `Fog`, `Snow` |
| `vehicles_involved` | Integer | `1` to `6` |
| `severity` *(target)* | Binary | `Minor` (`473` / `67.57%`) vs. `Serious` (`227` / `32.43%`) |

---

## Model Performance & Top Risk Conditions

Evaluated on the stratified 20% test split (`140` unseen accidents):

- **Test Accuracy:** `67.14%`
- **Recall (`Serious` class):** **`68.89%`** *(31 of 45 serious accidents caught)*
- **Confusion Matrix:** `63 TN` | `32 FP` | `14 FN` | `31 TP`

### Top 2 Risk Conditions (from Decision Tree `feature_importances_`)
1. **Higher `speed_limit`** (`num__speed_limit`) — **`60.42%`** relative importance
2. **More `vehicles_involved`** (`num__vehicles_involved`) — **`12.87%`** relative importance

### Verified Dashboard Scenarios (`app.py`)

| Scenario | Inputs | Serious Probability | Dispatch Alert |
|---|---|---:|---|
| **Low-Risk** | `40 km/h`, `Urban`, `Daylight`, `Clear`, `1` vehicle | **15.2%** | Low Risk – Standard Response |
| **High-Risk** | `100 km/h`, `Highway`, `Dark - Unlit`, `Fog`, `3` vehicles | **96.3%** | High Risk – Dispatch Ambulance Immediately |

---

## Quickstart (Run Locally)

### 1. Clone the repository
```bash
git clone https://github.com/ninad2008/Road-Accident.git
cd Road-Accident
```

### 2. Create a virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. (Optional) Regenerate the dataset and re-run the notebook
```bash
python generate_data.py
jupyter nbconvert --to notebook --execute --inplace accident_severity_model.ipynb
```

### 4. Launch the Traffic Police Streamlit Dashboard
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## Running in Google Colab

1. Open [Google Colab](https://colab.research.google.com) and upload `accident_severity_model.ipynb` (**File → Upload notebook**).
2. Upload `accidents_dataset.csv` into Colab's left **Files** panel (or upload `generate_data.py` and run `!python generate_data.py`).
3. Click **Runtime → Run all** to execute all cells and generate `severity_pipeline.joblib`.

---

## Human-in-the-Loop Disclaimer

This application uses synthetic data and scene-level features as a **decision-support prototype**. Predictions are designed to **assist—not replace—human dispatchers**, who must always prioritize live caller reports, injury details, and field judgment when allocating emergency medical units.
