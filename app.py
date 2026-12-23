from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.Pipeline.predict_pipeline import PredictPipeline
from src.Components.model_explainer import ModelExplainer


# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Customer Churn Prediction with Explainable AI",
    version="1.0.0"
)


# =========================================================
# INPUT DATA MODEL
# =========================================================

class CustomerData(BaseModel):

    Age: int
    Gender: str
    Tenure: int
    Usage_Frequency: int
    Support_Calls: int
    Payment_Delay: int
    Subscription_Type: str
    Contract_Length: str
    Total_Spend: float
    Last_Interaction: int


# =========================================================
# PREDICTION ENDPOINT
# =========================================================

@app.post("/predict")
async def predict_customer(data: CustomerData):

    try:

        # -------------------------------------------------
        # Convert API input into DataFrame
        # -------------------------------------------------

        import pandas as pd

        customer_data = pd.DataFrame(
            {
                "Age": [data.Age],
                "Gender": [data.Gender],
                "Tenure": [data.Tenure],
                "Usage Frequency": [data.Usage_Frequency],
                "Support Calls": [data.Support_Calls],
                "Payment Delay": [data.Payment_Delay],
                "Subscription Type": [data.Subscription_Type],
                "Contract Length": [data.Contract_Length],
                "Total Spend": [data.Total_Spend],
                "Last Interaction": [data.Last_Interaction]
            }
        )


        # =================================================
        # PREDICTION
        # =================================================

        predict_pipeline = PredictPipeline()

        prediction = predict_pipeline.predict(
            customer_data
        )

        prediction_value = int(prediction[0])


        # =================================================
        # CHURN LABEL
        # =================================================

        if prediction_value == 1:

            churn_result = "Customer is likely to Churn"

        else:

            churn_result = "Customer is likely to Stay"


        # =================================================
        # XAI
        # =================================================

        explainer = ModelExplainer()


        # -------------------------------------------------
        # SHAP EXPLANATION
        # -------------------------------------------------

        shap_explanation = None

        try:

            shap_explanation = explainer.explain_shap(
                customer_data
            )

        except Exception as e:

            shap_explanation = (
                f"SHAP explanation unavailable: {str(e)}"
            )


        # -------------------------------------------------
        # NATURAL LANGUAGE EXPLANATION
        # -------------------------------------------------

        natural_explanation = None

        try:

            natural_explanation = (
                explainer.generate_natural_language_explanation(
                    customer_data
                )
            )

        except Exception as e:

            natural_explanation = (
                f"Natural language explanation unavailable: "
                f"{str(e)}"
            )


        # =================================================
        # RETURN RESPONSE
        # =================================================

        return {

            "prediction": prediction_value,

            "result": churn_result,

            "shap_explanation": shap_explanation,

            "natural_explanation": natural_explanation

        }


    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/")
async def root():

    return {
        "message": "Customer Churn Prediction API is running"
    }