import streamlit as st
import pandas as pd
import numpy as np
import sys

from src.Components.model_explainer import ModelExplainer
from src.Pipeline.predict_pipeline import PredictPipeline

st.set_page_config(
    page_title= "Customer Churn Prediction + XAI",
    page_icon= "📊",
    layout= 'centered'
)

@st.cache_resource
def load_explainer():
    """Load the SHAP explainer once instead of on every button click."""
    return ModelExplainer(
        model_path="artifacts/model.pkl",
        encoder_path="artifacts/preprocessor.pkl",
        iqr_path="artifacts/iqr_bound.pkl",
        background_path="artifacts/shap_background.pkl"
    )


st.markdown(
    """
    <style>

    .main {
        padding-top: 20px;
    }

    .title {
        text-align: center;
        font-size: 40px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .stButton > button {
        width: 100%;
        height: 50px;
        font-size: 18px;
        font-weight: bold;
    }

    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="title"> Customer Churn Prediction</div>',
    unsafe_allow_html= True
)

with st.form("customer_churn_form"):

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)
    with col1:
        age= st.number_input("Age", min_value= 1, max_value= 120, value= 30, step= 1)

    with col2:
        gender= st.selectbox("Gender", options=['Male', 'Female'])

    col3, col4 = st.columns(2)
    with col3:
        tenure = st.number_input("Tenure", min_value= 0, max_value= 120, value= 12, step= 1)

    with col4:
        usage_frequency = st.number_input("Usage Frequency", min_value= 0, max_value= 100, value= 15, step= 1)

    col5, col6 = st.columns(2)
    with col5:
        support_calls = st.number_input("Support Calls", min_value= 0, max_value= 100, value= 3, step= 1)

    with col6:
        payment_delay = st.number_input("Payment Delay", min_value= 0, max_value= 365, value= 5, step= 1)

    
    col7, col8 = st.columns(2)
    with col7:
        subscription_type = st.selectbox(
            "Subscription Type",
            options= ["Basic", "Standard", "Premium"]
        )

    with col8:
        contract_length = st.selectbox(
            "Contract Length",
            options=["Monthly", "Quarterly", "Annual"]
        )

    col9, col10 = st.columns(2)
    with col9:
        total_spend = st.number_input(
            "Total Spend",
            min_value = 0.0,
            max_value= 1000000.0,
            value= 1000.0,
            step= 50.0
        )

    with col10:

        last_interaction = st.number_input(
            "Last Interaction",
            min_value=0,
            max_value=365,
            value=10,
            step=1
        )

    st.markdown("---")

    submitted= st.form_submit_button("Predict Customer Churn")

if submitted:
    try:
        customer_data = pd.DataFrame(
            {
                "Age": [age],
                "Gender": [gender],
                "Tenure": [tenure],
                "Usage Frequency": [usage_frequency],
                "Support Calls": [support_calls],
                "Payment Delay": [payment_delay],
                "Subscription Type": [subscription_type],
                "Contract Length": [contract_length],
                "Total Spend": [total_spend],
                "Last Interaction": [last_interaction]
            }
        )
        st.subheader("Customer Data")
        st.dataframe(customer_data, use_container_width=True)

        # ------------------------------------------------------------------
        # Prediction (PredictPipeline.predict returns: labels, probabilities)
        # ------------------------------------------------------------------
        predict_pipeline = PredictPipeline()
        prediction, probability = predict_pipeline.predict(customer_data)

        prediction_value = int(prediction[0])

        churn_probability = None
        confidence = None
        if probability is not None:
            churn_probability = float(probability[0][1])
            confidence = (
                churn_probability if prediction_value == 1
                else 1 - churn_probability
            )

        st.markdown("---")
        st.subheader("Prediction Result")

        if prediction_value == 1:
            st.error("⚠️ HIGH CHURN RISK — Customer is likely to churn.")
        else:
            st.success("✅ LOW CHURN RISK — Customer is likely to stay.")

        if churn_probability is not None:
            m1, m2 = st.columns(2)
            m1.metric("Churn Probability", f"{churn_probability:.1%}")
            m2.metric("Model Confidence", f"{confidence:.1%}")
            st.progress(min(max(churn_probability, 0.0), 1.0))

        # ------------------------------------------------------------------
        # Explainable AI (ModelExplainer.explain returns a dict)
        # ------------------------------------------------------------------
        st.markdown("---")
        st.subheader("Explainable AI")
        st.write(
            "The following factors explain why the model "
            "made this prediction."
        )

        try:
            explainer = load_explainer()
            result = explainer.explain(customer_data, top_n=10)

            # Guard against the two code paths disagreeing
            if result["prediction"] != prediction_value:
                st.warning(
                    "The explainer's prediction differs from the pipeline's "
                    "prediction. Check that both use the same preprocessing."
                )

            feature_df = result["feature_importance"]

            st.markdown("**Feature impact (SHAP values, top 10)**")
            st.bar_chart(
                feature_df.head(10).set_index("Feature")["SHAP Value"]
            )

            left, right = st.columns(2)
            with left:
                st.markdown("**🔺 Top churn drivers**")
                st.dataframe(
                    result["top_churn_drivers"][["Feature", "SHAP Value"]],
                    hide_index=True,
                    use_container_width=True
                )
            with right:
                st.markdown("**🔻 Top retention factors**")
                st.dataframe(
                    result["top_retention_factors"][["Feature", "SHAP Value"]],
                    hide_index=True,
                    use_container_width=True
                )

            with st.expander("Detailed explanations"):
                for item in result["explanations"]:
                    st.markdown(f"- {item['explanation']}")

        except Exception as shap_error:
            st.warning("SHAP explanation could not be generated.")
            st.caption(str(shap_error))

    except Exception as e:
        st.error("❌ An error occurred while making the prediction.")
        st.exception(e)