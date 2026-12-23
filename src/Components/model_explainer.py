import os
import sys
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from typing import List, Dict, Any

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

class ModelExplainer:

    def __init__(self, model_path, encoder_path, iqr_path, background_path= None):
        try:
            logging.info('Initializing Model Explainer')

            self.model = joblib.load(model_path)
            logging.info('Trained model loaded successfully')

            preprocessor = joblib.load(encoder_path)

            self.encoder = preprocessor['encoder']
            self.scaler = preprocessor['scaler']

            logging.info('Encoder and scaler loaded successfully')
            logging.info('Encoder Transformer loaded successfully')

            self.iqr_bound = joblib.load(iqr_path)
            logging.info('IQR bound loaded successfully')

            self.background_data = joblib.load(background_path)
            logging.info('SHAP background data loaded successfully')

            self.feature_names = [
                "Age",
                "Gender",
                "Tenure",
                "Usage Frequency",
                "Support Calls",
                "Payment Delay",
                "Subscription Type",
                "Contract Length",
                "Total Spend",
                "Last Interaction"
            ]

            self.numerical_feature_names = [
                "Age",
                "Tenure",
                "Usage Frequency",
                "Support Calls",
                "Payment Delay",
                "Total Spend",
                "Last Interaction"
            ]

            self.categorical_cols = [
                "Gender",
                "Subscription Type",
                "Contract Length"
            ]

            self.class_names = {
                0: 'No Churn',
                1: 'Churn'
            }

            self.thresholds = {
                "Age": 50,
                "Payment Delay": 10,
                "Support Calls": 3,
                "Total Spend": 1000,
                "Tenure": 12,
                "Usage Frequency": 15,
                "Last Interaction": 14,
            }

            self.feature_context = {

                "Age": {
                    "unit": "years",
                    "above":
                        "the customer is older than the "
                        "{threshold}-year comparison point",
                    "below":
                        "the customer is younger than the "
                        "{threshold}-year comparison point",
                },

                "Payment Delay": {
                    "unit": "days",
                    "above":
                        "the customer's payment delay is higher "
                        "than the {threshold}-day acceptable level",
                    "below":
                        "the customer's payment delay is within "
                        "the {threshold}-day acceptable level",
                },

                "Support Calls": {
                    "unit": "calls",
                    "above":
                        "the customer has made more than "
                        "{threshold} support calls, indicating "
                        "frequent support needs",
                    "below":
                        "the customer has made fewer than "
                        "{threshold} support calls",
                },

                "Total Spend": {
                    "unit": "currency units",
                    "above":
                        "the customer's spending is above the "
                        "{threshold} spending benchmark",
                    "below":
                        "the customer's spending is below the "
                        "{threshold} spending benchmark",
                },

                "Tenure": {
                    "unit": "months",
                    "above":
                        "the customer has been with the company "
                        "for more than {threshold} months",
                    "below":
                        "the customer has been with the company "
                        "for less than {threshold} months",
                },

                "Usage Frequency": {
                    "unit": "uses",
                    "above":
                        "the customer's usage is above the "
                        "{threshold}-use engagement benchmark",
                    "below":
                        "the customer's usage is below the "
                        "{threshold}-use engagement benchmark",
                },

                "Last Interaction": {
                    "unit": "days",
                    "above":
                        "the customer has gone more than "
                        "{threshold} days without interaction",
                    "below":
                        "the customer has interacted within the "
                        "last {threshold} days",
                },
            }
            logging.info('Model Explainer initialized successfully')

        except Exception as e:
            raise CustomException(e, sys)

    def preprocess_input(self, customer_data):
        try:
            logging.info('Starting customer input preprocessing')

            data = customer_data.copy()

            # -----------------------------
            # 1. Check Required Columns
            # -----------------------------
            missing_columns = [
                col for col in self.feature_names
                if col not in data.columns
            ]

            if missing_columns:
                raise ValueError(
                    f'Missing input columns: {missing_columns}'
                )

            # -----------------------------
            # 2. Remove CustomerID if present
            # -----------------------------
            if 'CustomerID' in data.columns:
                data = data.drop(columns=['CustomerID'])

            # -----------------------------
            # 3. IQR Outlier Handling
            # -----------------------------
            for col in self.numerical_feature_names:

                if col in self.iqr_bound:

                    lower, upper = self.iqr_bound[col]

                    data[col] = data[col].clip(
                        lower=lower,
                        upper=upper
                    )

            # -----------------------------
            # 4. Encoding + Numerical Passthrough
            # -----------------------------
            encoded_data = self.encoder.transform(data)

            # ColumnTransformer was created with
            # set_output(transform='pandas')
            # so normally this will already be a DataFrame.

            if not isinstance(encoded_data, pd.DataFrame):

                if hasattr(
                    self.encoder,
                    'get_feature_names_out'
                ):
                    feature_names = (
                        self.encoder
                        .get_feature_names_out()
                    )
                else:
                    feature_names = [
                        f'feature_{i}'
                        for i in range(
                            encoded_data.shape[1]
                        )
                    ]

                encoded_data = pd.DataFrame(
                    encoded_data,
                    columns=feature_names,
                    index=data.index
                )

            # -----------------------------
            # 5. Standard Scaling
            # -----------------------------
            scaled_data = self.scaler.transform(
                encoded_data
            )

            # -----------------------------
            # 6. Convert back to DataFrame
            # -----------------------------
            feature_names = self.encoder.get_feature_names_out()

            processed_data = pd.DataFrame(
                scaled_data,
                columns=feature_names,
                index=data.index
            )

            logging.info(
                'Customer input preprocessing completed successfully'
            )

            return processed_data

        except Exception as e:
            raise CustomException(e, sys)

    def predict(self, customer_data):
        try:
            processed_data= self.preprocess_input(customer_data)

            prediction = self.model.predict(processed_data)[0]

            probability = self.model.predict_proba(processed_data)[0]

            predicted_class = int(prediction)

            predicted_class_name = self.class_names.get(predicted_class, str(predicted_class))

            confidence = float(probability[predicted_class])

            churn_probability = float(probability[1])

            result = {
                "prediction": predicted_class,
                "prediction_name": predicted_class_name,
                "churn_probability": churn_probability,
                "confidence": confidence
            }
            logging.info(f'Prediciton generated: {predicted_class_name}')

            return result
        except Exception as e:
            raise CustomException(e, sys)

    def get_shap_values(self, processed_data, predicted_class):
        try:
            logging.info('Generating SHAP values')

            explainer = shap.TreeExplainer(self.model)

            shap_values = explainer.shap_values(processed_data)

            if isinstance(shap_values, list):

                feature_shap = shap_values[predicted_class][0]
                base_value = explainer.expected_value[predicted_class]

            else:

                if len(shap_values.shape) == 3:
                    feature_shap = shap_values[0,:,predicted_class]
                    base_value = explainer.expected_value[predicted_class]
                else:
                    feature_shap = shap_values[0]
                    base_value = explainer.expected_value

            return(
                explainer,
                feature_shap,
                base_value
            )
        except Exception as e:
            raise CustomException(e, sys)

    def get_feature_importance(self, processed_data, predicted_class):
        try:
            explainer, feature_shap, base_value = self.get_shap_values(processed_data, predicted_class)

            feature_names = processed_data.columns.tolist()

            feature_df = pd.DataFrame({
                "Feature": feature_names,
                "Feature Value": processed_data.iloc[0].values,
                "SHAP Value": feature_shap
            })

            feature_df["Impact"] = feature_df['SHAP Value'].abs()

            feature_df = feature_df.sort_values(by= 'Impact', ascending= False).reset_index(drop= True)

            return feature_df
        except Exception as e:
            raise CustomException(e, sys)

    def generate_explanation(self,feature,value,shap_value):
        try:
            if feature in self.thresholds:

                threshold = self.thresholds[feature]

                if value > threshold:
                    comparison = "above"

                elif value < threshold:
                    comparison = "below"

                else:
                    comparison = "at"

                context = self.feature_context[feature]

                unit = context["unit"]

               
                if comparison == "at":

                    threshold_explanation = (
                        f"{feature} is {value:.2f} {unit}, "
                        f"which is exactly at the threshold of "
                        f"{threshold} {unit}"
                    )

                    meaning = (
                        f"the customer is exactly at the "
                        f"{threshold} {unit} comparison level"
                    )

                else:

                    threshold_explanation = (
                        f"{feature} is {value:.2f} {unit}, "
                        f"which is {comparison} the threshold "
                        f"of {threshold} {unit}"
                    )

                    meaning = (
                        context[comparison].format(
                            threshold=threshold
                        )
                    )

               
                if shap_value > 0:

                    model_effect = (
                        "According to SHAP, this feature "
                        "pushed the prediction toward Churn"
                    )

                elif shap_value < 0:

                    model_effect = (
                        "According to SHAP, this feature "
                        "pushed the prediction away from Churn"
                    )

                else:

                    model_effect = (
                        "According to SHAP, this feature "
                        "had negligible effect on the prediction"
                    )

                return (
                    f"{threshold_explanation}. "
                    f"This means {meaning}. "
                    f"{model_effect} "
                    f"(SHAP = {shap_value:+.4f})."
                )

            else:

                if value == 1:
                    feature_state = "is present"

                elif value == 0:
                    feature_state = "is not present"

                else:
                    feature_state = (
                        f"has a value of {value:.2f}"
                    )

                if shap_value > 0:

                    model_effect = (
                        "and this feature pushed the "
                        "prediction toward Churn"
                    )

                elif shap_value < 0:

                    model_effect = (
                        "and this feature pushed the "
                        "prediction away from Churn"
                    )

                else:

                    model_effect = (
                        "and this feature had negligible "
                        "effect on the prediction"
                    )

                return (
                    f"{feature} {feature_state} for this "
                    f"customer, {model_effect} "
                    f"(SHAP = {shap_value:+.4f})."
                )

        except Exception as e:
            raise CustomException(e, sys)

    def explain(self,customer_data,top_n=10):
        try:

            logging.info(
                "Starting complete model explanation"
            )

            prediction_result = self.predict(customer_data)

            predicted_class = prediction_result["prediction"]

            processed_data = self.preprocess_input(customer_data)

            feature_df = self.get_feature_importance(processed_data,predicted_class)

            explanations = []

            for _, row in feature_df.head(top_n).iterrows():

                explanation = self.generate_explanation(
                    feature=row["Feature"],
                    value=float(row["Feature Value"]),
                    shap_value=float(row["SHAP Value"])
                )

                explanations.append({
                    "feature": row["Feature"],
                    "value": float(row["Feature Value"]),
                    "shap_value": float(row["SHAP Value"]),
                    "impact": float(row["Impact"]),
                    "explanation": explanation
                })

           
            positive_features = (
                feature_df[
                    feature_df["SHAP Value"] > 0
                ]
                .head(3)
            )

            negative_features = (
                feature_df[
                    feature_df["SHAP Value"] < 0
                ]
                .head(3)
            )

            result = {

                "prediction":
                    prediction_result["prediction"],

                "prediction_name":
                    prediction_result["prediction_name"],

                "churn_probability":
                    prediction_result["churn_probability"],

                "confidence":
                    prediction_result["confidence"],

                "feature_importance":
                    feature_df,

                "explanations":
                    explanations,

                "top_churn_drivers":
                    positive_features,

                "top_retention_factors":
                    negative_features
            }

            logging.info(
                "Model explanation generated successfully"
            )

            return result

        except Exception as e:
            raise CustomException(e, sys)


    def plot_waterfall(self,customer_data,max_display=15):
        try:

            prediction_result = self.predict(
                customer_data
            )

            predicted_class = (
                prediction_result["prediction"]
            )

            processed_data = self.preprocess_input(
                customer_data
            )

            (
                explainer,
                feature_shap,
                base_value
            ) = self.get_shap_values(
                processed_data,
                predicted_class
            )

            waterfall_explanation = shap.Explanation(

                values=feature_shap,

                base_values=base_value,

                data=processed_data.iloc[0].values,

                feature_names=
                    processed_data.columns.tolist()
            )

            shap.plots.waterfall(
                waterfall_explanation,
                max_display=max_display,
                show=False
            )

            plt.tight_layout()

            return plt.gcf()

        except Exception as e:
            raise CustomException(e, sys)