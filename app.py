
import streamlit as st
import pandas as pd
import joblib
from io import BytesIO


# 1. PAGE CONFIGURATION


st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

# 1A. MODERN DARK THEME + BACKGROUND/UI ANIMATIONS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root { color-scheme: dark; }
html, body, [data-testid="stAppViewContainer"] {
    background: #07111f;
    color: #e7eefb;
    font-family: 'Inter', sans-serif;
}
[data-testid="stAppViewContainer"] {
    background: linear-gradient(-45deg, #07111f, #0b1b33, #102747, #09182b);
    background-size: 350% 350%;
    animation: gradientFlow 22s ease infinite;
}
@keyframes gradientFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes softGlow {
    0%, 100% { box-shadow: 0 0 0 rgba(56, 189, 248, 0); }
    50% { box-shadow: 0 0 22px rgba(56, 189, 248, .12); }
}
[data-testid="stHeader"] { background: rgba(7, 17, 31, .55); }
[data-testid="stToolbar"] { right: 1rem; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081526, #0c2038);
    border-right: 1px solid rgba(125, 180, 230, .14);
}
[data-testid="stMarkdownContainer"] a { color: #67d7ff; }
div[data-testid="stForm"] { padding: 1.25rem; }
div[data-testid="stRadio"] > label { font-weight: 700; }
.stCaption { color: #9db4d0 !important; }

[data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
    animation: fadeUp .65s ease-out both;
}
h1, h2, h3, p, label, [data-testid="stCaptionContainer"] {
    color: #e7eefb !important;
}
h1 { font-weight: 800 !important; letter-spacing: -1.2px; }
h2, h3 { font-weight: 700 !important; }
[data-testid="stMetric"], [data-testid="stForm"],
[data-testid="stFileUploader"], [data-testid="stDataFrame"],
[data-testid="stAlert"], [data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(18, 42, 70, .78), rgba(8, 23, 42, .78));
    border: 1px solid rgba(125, 180, 230, .20);
    border-radius: 18px;
    padding: 14px;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: 0 12px 34px rgba(0, 0, 0, .16);
    animation: fadeUp .55s ease-out both;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(56, 189, 248, .38);
    box-shadow: 0 14px 38px rgba(14, 165, 233, .10);
}
[data-testid="stMetric"] { transition: transform .25s ease, border-color .25s ease; }
[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: rgba(56, 189, 248, .55);
    animation: softGlow 2.5s ease-in-out infinite;
}
.stButton > button, .stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    border: 1px solid rgba(56, 189, 248, .42);
    border-radius: 12px;
    color: #f4f9ff;
    background: linear-gradient(110deg, #075985, #2563eb);
    font-weight: 650;
    transition: transform .2s ease, box-shadow .2s ease, filter .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(14, 165, 233, .25);
    filter: brightness(1.12);
}
.stTextInput input, .stNumberInput input,
[data-baseweb="select"] > div, textarea {
    background: rgba(7, 20, 37, .88) !important;
    color: #f1f7ff !important;
    border-color: rgba(125, 180, 230, .28) !important;
    border-radius: 10px !important;
}
[data-baseweb="tab-list"] { gap: 8px; }
[data-baseweb="tab"] {
    background: rgba(13, 31, 54, .62);
    border-radius: 10px 10px 0 0;
}
hr { border-color: rgba(125, 180, 230, .2); }
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #06b6d4, #3b82f6);
}
.hero-panel {
    position: relative;
    overflow: hidden;
    min-height: 220px;
    margin: 1.2rem 0 1.5rem;
    padding: 2rem 2.2rem;
    border: 1px solid rgba(125, 180, 230, .25);
    border-radius: 24px;
    background: linear-gradient(115deg, rgba(8, 47, 73, .88), rgba(30, 64, 175, .58), rgba(8, 25, 48, .92));
    background-size: 220% 220%;
    animation: gradientFlow 16s ease infinite, fadeUp .7s ease-out both;
    box-shadow: 0 18px 48px rgba(0, 0, 0, .22);
}
.hero-content { position: relative; z-index: 2; max-width: 760px; }
.hero-eyebrow {
    color: #7dd3fc; font-size: .72rem; font-weight: 800;
    letter-spacing: .16em; margin-bottom: .8rem;
}
.hero-heading {
    color: #f5f9ff; font-size: clamp(1.8rem, 4vw, 2.8rem);
    font-weight: 800; line-height: 1.08; letter-spacing: -.04em;
}
.hero-heading span {
    background: linear-gradient(90deg, #67e8f9, #93c5fd, #c4b5fd);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-subtitle { color: #c3d5eb; margin-top: .8rem; max-width: 650px; }
.hero-tags { display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.2rem; }
.hero-tags span {
    color: #d9f3ff; font-size: .75rem; padding: .38rem .7rem;
    border: 1px solid rgba(186, 230, 253, .24); border-radius: 999px;
    background: rgba(7, 25, 45, .34);
}
.hero-orb {
    position: absolute; border-radius: 50%; filter: blur(2px);
    opacity: .28; pointer-events: none; animation: orbFloat 9s ease-in-out infinite;
}
.orb-one { width: 230px; height: 230px; right: 8%; top: -80px; background: #22d3ee; }
.orb-two { width: 170px; height: 170px; right: 25%; bottom: -105px; background: #818cf8; animation-delay: -3s; }
@keyframes orbFloat {
    0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
    50% { transform: translate3d(-18px, 18px, 0) scale(1.08); }
}
[data-testid="stMetricValue"] { color: #f4f9ff !important; font-weight: 800; }
[data-testid="stMetricLabel"] { color: #a9c2df !important; }
[data-testid="stDataFrame"] { border-radius: 16px; overflow: hidden; }
.stProgress > div > div > div > div { background: linear-gradient(90deg, #06b6d4, #3b82f6, #8b5cf6); }
.stSelectbox, .stNumberInput, .stTextInput { transition: transform .2s ease; }
.stSelectbox:focus-within, .stNumberInput:focus-within, .stTextInput:focus-within {
    transform: translateY(-1px);
}
@media (max-width: 700px) {
    .hero-panel { padding: 1.4rem; min-height: 240px; }
    .hero-tags { gap: .35rem; }
}
/* Respect visitors who prefer reduced motion. */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""", unsafe_allow_html=True)


# 2. LOAD TRAINED MODEL


@st.cache_resource
def load_model():
    artifact = joblib.load("credit_default_model.pkl")

    # Supports both dictionary artifact and raw pipeline
    if isinstance(artifact, dict):
        model = artifact["model"]
        features = artifact["feature_names"]
    else:
        model = artifact
        features = list(model.feature_names_in_)

    return model, features

try:
    model, features = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# 3. FEATURE GROUPS


feature_groups = {
    "Customer Information": [
        "LIMIT_BAL",
        "AGE",
        
    ],

    "Repayment Status": [
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6"
    ],

    "Bill Amounts": [
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6"
    ],

    "Previous Payments": [
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6"
    ]
}

# Ensure the app's feature groups match the saved model
grouped_features = [
    feature
    for group in feature_groups.values()
    for feature in group
]

if set(grouped_features) != set(features):
    st.error(
        "Feature mismatch! Check the feature names "
        "saved with your trained model."
    )
    st.stop()


# 4. HEADER


st.title("💳 Credit Card Default Prediction")

st.write(
    "An ML-powered application to estimate "
    "the probability of credit card payment default."
)

st.markdown("""
<div class="hero-panel">
  <div class="hero-orb orb-one"></div>
  <div class="hero-orb orb-two"></div>
  <div class="hero-content">
    <div class="hero-eyebrow">AI • MACHINE LEARNING • RISK ANALYTICS</div>
    <div class="hero-heading">Smarter insights for<br><span>credit risk assessment</span></div>
    <div class="hero-subtitle">Evaluate individual customers or analyze multiple records with your trained prediction pipeline.</div>
    <div class="hero-tags"><span>● Model ready</span><span>● Individual analysis</span><span>● Bulk CSV</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

st.divider()


# 5. SELECT PREDICTION MODE


mode = st.radio(
    "Choose Prediction Method",
    [
        "Individual Prediction",
        "Bulk Prediction (CSV Upload)"
    ],
    horizontal=True
)

st.divider()


# OPTION 1: INDIVIDUAL PREDICTION


if mode == "Individual Prediction":

    st.subheader("Individual Customer Assessment")
    st.caption("Complete the four guided steps. Customer name is stored for the report only; age remains a model input.")

    # Initialize customer metadata (not used by the ML model)
    if "individual_name" not in st.session_state:
        st.session_state["individual_name"] = ""

    # Initialize model feature values before creating their widgets.
    # This prevents KeyError when the final step reads earlier-step inputs.
    for feature in features:
        key = f"individual_{feature}"
        if key not in st.session_state:
            if feature.startswith("PAY_"):
                st.session_state[key] = 0
            elif feature == "AGE":
                st.session_state[key] = 30
            elif feature == "LIMIT_BAL":
                st.session_state[key] = 50000.0
            else:
                st.session_state[key] = 0.0

    # Initialize current step
    if "current_step" not in st.session_state:
        st.session_state.current_step = 0

    if "individual_result" not in st.session_state:
        st.session_state.individual_result = None

    steps = list(feature_groups.items())

    current_step = st.session_state.current_step
    step_name, step_features = steps[current_step]

    # Progress indicator
    st.progress((current_step + 1) / len(steps))

    st.caption(
        f"Step {current_step + 1} of {len(steps)}"
    )

    st.subheader(step_name)

    st.write(
        "Enter the customer's information below."
    )

    with st.form(key=f"step_form_{current_step}"):

        if current_step == 0:
            st.text_input(
                "Customer Name",
                key="individual_name",
                placeholder="Enter customer name (optional)"
            )

        col1, col2 = st.columns(2)

        for i, feature in enumerate(step_features):

            with (col1 if i % 2 == 0 else col2):

                if feature.startswith("PAY_"):

                    value = st.selectbox(
                        feature,
                        options=list(range(-2, 10)),
                        key=f"individual_{feature}"
                    )

                elif feature == "AGE":

                    value = st.number_input(
                        "Customer Age",
                        min_value=18,
                        max_value=100,
                        step=1,
                        key=f"individual_{feature}"
                    )

                elif feature == "LIMIT_BAL":

                    value = st.number_input(
                        "Credit Limit (NT$)",
                        min_value=0.0,
                        step=1000.0,
                        key=f"individual_{feature}"
                    )

                else:

                    value = st.number_input(
                        feature + " (NT$)",
                        key=f"individual_{feature}"
                    )

        submit_label = (
            "Next →"
            if current_step < len(steps) - 1
            else "Predict Default"
        )

        submitted = st.form_submit_button(
            submit_label,
            use_container_width=True
        )

    # Handle Next / Predict
    if submitted:

        if current_step < len(steps) - 1:

            st.session_state.current_step += 1
            st.rerun()

        else:

            input_data = {
                feature: st.session_state[
                    f"individual_{feature}"
                ]
                for feature in features
            }

            input_df = pd.DataFrame(
                [input_data],
                columns=features
            )

            with st.spinner("Analyzing customer details and generating prediction..."):
                prediction = model.predict(input_df)[0]

                probability = model.predict_proba(
                    input_df
                )[0][1]

            st.session_state.individual_result = {
                "prediction": prediction,
                "probability": probability,
                "customer_name": st.session_state.get("individual_name", ""),
                "customer_age": st.session_state.get("individual_AGE")
            }

    # Previous button
    if current_step > 0:

        if st.button("← Previous"):

            st.session_state.current_step -= 1
            st.rerun()

    # Display prediction result
    result = st.session_state.individual_result

    if result is not None:

        st.divider()
        st.subheader("Prediction Result")

        if result.get("customer_name"):
            st.write(f"**Customer Name:** {result['customer_name']}")
        st.write(f"**Customer Age:** {result.get('customer_age', 'N/A')}")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Default Probability",
                f"{result['probability']:.2%}"
            )

        with col2:
            st.metric(
                "Prediction",
                "Default" if result["prediction"] == 1
                else "No Default"
            )

        st.markdown("**Default risk probability**")
        st.progress(float(result["probability"]))

        if result["prediction"] == 1:
            st.error(
                "Customer is predicted to Default."
            )
        else:
            st.success(
                "Customer is predicted to Not Default."
            )

        individual_report = pd.DataFrame([{
            "Customer_Name": result.get("customer_name", ""),
            "Customer_Age": result.get("customer_age", ""),
            "Default_Prediction": result["prediction"],
            "Default_Probability": result["probability"],
            "Prediction_Label": (
                "Default" if result["prediction"] == 1 else "No Default"
            )
        }])

        st.download_button(
            label="Download Customer Prediction CSV",
            data=individual_report.to_csv(index=False).encode("utf-8"),
            file_name="individual_customer_prediction.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("New Prediction"):

            st.session_state.current_step = 0
            st.session_state.individual_result = None

            for feature in features:
                st.session_state.pop(
                    f"individual_{feature}", None
                )

            st.rerun()


# OPTION 2: BULK PREDICTION


elif mode == "Bulk Prediction (CSV Upload)":

    st.subheader("Bulk Customer Prediction")

    st.write(
        "Upload a CSV file containing multiple customer "
        "records. The model will predict all customers."
    )

    # Download template
    template = pd.DataFrame(
        columns=["Name"] + features
    )

    template_csv = template.to_csv(index=False)

    st.download_button(
        label="Download CSV Template",
        data=template_csv,
        file_name="credit_default_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            st.write("Uploaded Data Preview")
            st.dataframe(input_df.head())

            missing_features = [
                feature
                for feature in features
                if feature not in input_df.columns
            ]

            if missing_features:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_features)
                )

            elif len(input_df) == 0:

                st.warning("Your CSV file is empty.")

            else:

                # Keep exactly the model's feature columns
                prediction_df = input_df[
                    features
                ].copy()

                # Convert all model inputs to numeric
                for feature in features:

                    prediction_df[feature] = pd.to_numeric(
                        prediction_df[feature],
                        errors="coerce"
                    )

                # Check missing and invalid values
                if prediction_df.isnull().any().any():

                    bad_columns = (
                        prediction_df.columns[
                            prediction_df.isnull().any()
                        ].tolist()
                    )

                    st.error(
                        "Missing or invalid numeric values "
                        "found in: "
                        + ", ".join(bad_columns)
                    )

                elif len(prediction_df) > 10000:

                    st.error(
                        "Please upload a file with "
                        "10,000 or fewer records."
                    )

                else:

                    if st.button(
                        "Predict All Customers",
                        use_container_width=True
                    ):

                        with st.spinner("Analyzing customer records..."):
                            predictions = model.predict(
                                prediction_df
                            )

                            probabilities = model.predict_proba(
                                prediction_df
                            )[:, 1]

                        results_df = input_df.copy()

                        results_df["Default_Prediction"] = (
                            predictions
                        )

                        results_df["Default_Probability"] = (
                            probabilities
                        )

                        results_df["Prediction_Label"] = [
                            "Default" if p == 1
                            else "No Default"
                            for p in predictions
                        ]

                        st.session_state.bulk_results = (
                            results_df
                        )

            # Display results saved in session
            if "bulk_results" in st.session_state:

                results_df = st.session_state.bulk_results

                st.divider()
                st.subheader("Bulk Prediction Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Customers",
                    len(results_df)
                )

                col2.metric(
                    "Predicted Defaulters",
                    int(
                        (results_df["Default_Prediction"] == 1)
                        .sum()
                    )
                )

                col3.metric(
                    "Predicted Non-Defaulters",
                    int(
                        (results_df["Default_Prediction"] == 0)
                        .sum()
                    )
                )

                st.markdown("#### Prediction Overview")
                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:
                    prediction_counts = (
                        results_df["Prediction_Label"]
                        .value_counts()
                        .reindex(["Default", "No Default"], fill_value=0)
                    )
                    st.caption("Customer classification")
                    st.bar_chart(
                        prediction_counts,
                        color="#38bdf8",
                        use_container_width=True
                    )

                with chart_col2:
                    st.caption("Default probability distribution")
                    probability_bins = pd.cut(
                        results_df["Default_Probability"],
                        bins=[0, .2, .4, .6, .8, 1.000001],
                        labels=["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"],
                        include_lowest=True
                    )
                    probability_counts = (
                        probability_bins.value_counts(sort=False)
                        .reindex(["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"], fill_value=0)
                    )
                    st.bar_chart(
                        probability_counts,
                        color="#818cf8",
                        use_container_width=True
                    )

                st.dataframe(
                    results_df,
                    use_container_width=True
                )

                csv_data = results_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="credit_default_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Error processing CSV: {e}")


# FOOTER


st.divider()

st.caption(
    "Developed using Python, Scikit-learn and Streamlit. "
    "Predictions are estimates for educational purposes, "
    "not standalone financial decisions."
)
