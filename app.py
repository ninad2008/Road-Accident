"""Traffic Police Dashboard — Road Accident Severity Predictor (Streamlit App)."""

# Path locates files reliably relative to this script's folder
from pathlib import Path
# joblib loads our saved Scikit-Learn ML pipeline (.joblib file)
import joblib
# Pandas packages user inputs into a 1-row DataFrame matching training columns
import pandas as pd
# Streamlit builds the interactive web UI directly from Python code
import streamlit as st

# Point to severity_pipeline.joblib stored in the same directory as app.py
MODEL_PATH = Path(__file__).resolve().parent / "severity_pipeline.joblib"
PAGE_TITLE = "Road Accident Severity Predictor – Traffic Police Dashboard"


# Must be the first Streamlit command: configures browser tab title, emoji icon, and page width
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🚓",
    layout="centered",
)


# @st.cache_resource loads the ML model ONCE and keeps it in memory.
# Without this, Streamlit would reload the .joblib file from disk every time a user moves a slider.
@st.cache_resource
def load_pipeline():
    """Load the serialized Scikit-Learn severity classification pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run accident_severity_model.ipynb first."
        )
    return joblib.load(MODEL_PATH)


def get_top_risk_factors(pipeline) -> list[tuple[str, float]]:
    """Extract the top two feature importances from the trained Decision Tree."""
    # Unpack the two stages stored inside the saved Scikit-Learn Pipeline
    preprocessor = pipeline.named_steps["preprocessor"]  # ColumnTransformer (OneHotEncoder + passthrough)
    classifier = pipeline.named_steps["classifier"]      # Trained DecisionTreeClassifier

    # Get the encoded column names (e.g. 'num__speed_limit', 'cat__weather_Fog')
    # and the importance score (0 to 1, summing to 1) for each feature
    names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    # Map technical encoded column names to cleaner labels for the dashboard UI
    label_map = {
        "num__speed_limit": "Speed Limit (higher posted speed limits)",
        "num__vehicles_involved": "Vehicles Involved (multi-vehicle collisions)",
    }

    # Pair each feature name with its importance score and sort from highest to lowest
    ranked = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)
    top_two = []
    for raw_name, score in ranked[:2]:
        # Use our friendly label if available; otherwise strip prefixes like 'cat__' / 'num__'
        readable = label_map.get(
            raw_name,
            raw_name.replace("cat__", "").replace("num__", "").replace("_", " ").title(),
        )
        top_two.append((readable, float(score)))
    return top_two


def main() -> None:
    # --- Header Banner ---
    # Inject custom CSS + HTML via st.markdown to give the app a navy Traffic Police theme
    st.markdown(
        """
        <style>
        .tp-banner {
            background: linear-gradient(135deg, #0b1f3a 0%, #16325c 65%, #1e4278 100%);
            border-left: 6px solid #f59e0b;
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1.25rem;
            color: #f8fafc;
        }
        .tp-badge {
            display: inline-block;
            background-color: rgba(245, 158, 11, 0.18);
            border: 1px solid #f59e0b;
            color: #fcd34d;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .tp-title {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.25;
            color: #ffffff;
        }
        .tp-subtitle {
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #cbd5e1;
        }
        </style>
        <div class="tp-banner">
            <div class="tp-badge">Traffic Police Control Center</div>
            <h1 class="tp-title">🚓 Road Accident Severity Predictor – Traffic Police Dashboard</h1>
            <p class="tp-subtitle">
                Enter reported crash scene conditions to estimate serious-injury risk and guide ambulance dispatch priority.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load the trained pipeline; if the file is missing, display an error and stop the app cleanly
    try:
        pipeline = load_pipeline()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    # Split the page into two side-by-side columns:
    # Left column (slightly wider at 1.15) = input widgets; Right column (1.0) = live prediction output
    col_inputs, col_output = st.columns([1.15, 1.0], gap="large")

    # --- Left Column: Crash Scene Input Controls ---
    # Whenever any widget value changes, Streamlit automatically re-runs main() from top to bottom
    with col_inputs:
        st.subheader("Incident Conditions")

        # Numeric slider for speed limit: 30 to 120 km/h in steps of 10 (default 60)
        speed_limit = st.slider(
            label="Speed Limit (km/h)",
            min_value=30,
            max_value=120,
            value=60,
            step=10,
            help="Posted speed limit at the crash location.",
        )

        # Dropdown for road type (index=1 selects "Urban" as the default option)
        road_type = st.selectbox(
            label="Road Type",
            options=["Highway", "Urban", "Rural", "Intersection"],
            index=1,
        )

        # Dropdown for lighting condition (default "Daylight")
        light_condition = st.selectbox(
            label="Lighting Condition",
            options=["Daylight", "Dark - Lit", "Dark - Unlit"],
            index=0,
        )

        # Dropdown for weather condition (default "Clear")
        weather = st.selectbox(
            label="Weather Condition",
            options=["Clear", "Rain", "Fog", "Snow"],
            index=0,
        )

        # Integer input for number of vehicles involved (1 to 6, default 2)
        vehicles_involved = st.number_input(
            label="Vehicles Involved",
            min_value=1,
            max_value=6,
            value=2,
            step=1,
            help="Total number of vehicles involved in the incident (1–6).",
        )

    # --- Model Prediction ---
    # Build a 1-row Pandas DataFrame with the EXACT column names used when training the pipeline.
    # Because OneHotEncoder is saved inside the pipeline, we can pass raw strings like "Highway" directly.
    input_df = pd.DataFrame(
        [
            {
                "road_type": road_type,
                "light_condition": light_condition,
                "weather": weather,
                "speed_limit": int(speed_limit),
                "vehicles_involved": int(vehicles_involved),
            }
        ]
    )

    # Find which column of predict_proba() corresponds to the "Serious" class
    # (safer than hardcoding index 1 in case class order ever changes)
    classes = list(pipeline.classes_)
    serious_idx = classes.index("Serious")
    # predict_proba returns [[P(Minor), P(Serious)]] for our single input row; grab P(Serious)
    prob = float(pipeline.predict_proba(input_df)[0][serious_idx])

    # --- Right Column: Risk Metric & Dispatch Recommendation ---
    with col_output:
        st.subheader("Dispatch Assessment")

        # Prominently display the Serious probability formatted as a percentage (e.g. "96.3%")
        st.metric(
            label="Serious Accident Probability",
            value=f"{prob:.1%}",
        )

        # Visual progress bar clamped safely between 0.0 and 1.0
        st.progress(min(max(prob, 0.0), 1.0), text="Estimated Severity Risk Level")

        # 50% decision threshold: red high-risk alert vs green low-risk alert
        if prob >= 0.50:
            st.error(
                "🚨 **High Risk – Dispatch Ambulance Immediately**\n\n"
                "Estimated serious-accident probability is at or above the 50% alert threshold. "
                "Prioritize emergency medical and traffic response units."
            )
        else:
            st.success(
                "✅ **Low Risk – Standard Response**\n\n"
                "Estimated serious-accident probability is below the 50% alert threshold. "
                "Follow standard traffic patrol dispatch protocol."
            )

        # Compact one-line summary of the currently selected crash inputs
        st.caption(
            f"Scene summary: **{road_type}** · **{speed_limit} km/h** · "
            f"**{light_condition}** · **{weather}** · **{int(vehicles_involved)} vehicle(s)**"
        )

    st.divider()

    # --- Bottom Expandable Info Box ---
    # Dynamically reads the top 2 risk factors from the loaded model and reminds dispatchers
    # that ML predictions are decision-support tools, not replacements for human judgment.
    top_factors = get_top_risk_factors(pipeline)
    with st.expander("ℹ️ Model Risk Insights & Dispatcher Advisory"):
        st.markdown("**Top 2 Risk Factors Identified by the Model:**")
        for rank, (factor_name, importance) in enumerate(top_factors, start=1):
            st.markdown(f"{rank}. **{factor_name}** — `{importance:.1%}` relative importance")
        st.markdown(
            "\n*Dispatcher Reminder: This severity estimate is a decision-support tool designed to assist—not replace—human dispatchers. "
            "Always incorporate caller reports, injury details, and real-time field judgment when assigning emergency units.*"
        )


# Entry point when running `streamlit run app.py`
if __name__ == "__main__":
    main()
