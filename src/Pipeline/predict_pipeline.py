import os 
import sys
import joblib
import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object

from src.Components.model_explainer import ModelExplainer

class PredictPipeline:
    def __init__(self):
        pass

    # def predict(self, features):
    #     try:
    #         model = load_object('artifacts/model.pkl')
    #         preprocessor = load_object('artifacts/preprocessor.pkl')

    #         transform_data = preprocessor.transform(features)
    #         prediction = model.predict(transform_data)

    #         probability = model.predict_proba(transform_data)

    #         return prediction, probability
    #     except Exception as e:
    #         raise CustomException(e, sys)

    def predict(self, features):

        try:
            logging.info("Starting prediction pipeline")

            # ==================================================
            # 1. Load model
            # ==================================================
            model = load_object(
                "artifacts/model.pkl"
            )

            # ==================================================
            # 2. Load preprocessing artifacts
            # ==================================================
            preprocessor = load_object(
                "artifacts/preprocessor.pkl"
            )

            encoder = preprocessor["encoder"]
            scaler = preprocessor["scaler"]

            # ==================================================
            # 3. Make sure input is a DataFrame
            # ==================================================
            if not isinstance(features, pd.DataFrame):
                features = pd.DataFrame(features)

            features = features.copy()

            # ==================================================
            # 4. Remove CustomerID if it exists
            # ==================================================
            if "CustomerID" in features.columns:

                features = features.drop(
                    columns=["CustomerID"]
                )

            # ==================================================
            # 5. Define numerical columns
            # ==================================================
            numerical_cols = [
                "Age",
                "Tenure",
                "Usage Frequency",
                "Support Calls",
                "Payment Delay",
                "Total Spend",
                "Last Interaction"
            ]

            # ==================================================
            # 6. Load IQR bounds
            # ==================================================
            iqr_bound_path = (
                "artifacts/iqr_bound.pkl"
            )

            if os.path.exists(iqr_bound_path):

                iqr_bound = load_object(
                    iqr_bound_path
                )

                # Apply the SAME outlier treatment
                # used during training
                for col in numerical_cols:

                    if col in features.columns:

                        lower_limit, upper_limit = (
                            iqr_bound[col]
                        )

                        features[col] = features[col].clip(
                            lower=lower_limit,
                            upper=upper_limit
                        )

            # ==================================================
            # 7. Apply OneHotEncoder / ColumnTransformer
            # ==================================================
            logging.info(
                "Applying categorical encoding"
            )

            encoded_data = encoder.transform(
                features
            )

            # ==================================================
            # 8. Apply StandardScaler
            # ==================================================
            logging.info(
                "Applying StandardScaler"
            )

            transform_data = scaler.transform(
                encoded_data
            )

            # ==================================================
            # 9. Prediction
            # ==================================================
            logging.info(
                "Making model prediction"
            )

            prediction = model.predict(
                transform_data
            )

            # ==================================================
            # 10. Prediction probability
            # ==================================================
            if hasattr(model, "predict_proba"):

                probability = model.predict_proba(
                    transform_data
                )

            else:

                probability = None

            logging.info(
                "Prediction completed successfully"
            )

            return prediction, probability

        except Exception as e:

            raise CustomException(
                e,
                sys
            )
    def predict_with_explanation(self, features, top_n= 10):
        try:
            explainer = ModelExplainer()

            result = explainer.explain(features, top_n = top_n)

            return result
        except Exception as e:
            raise CustomException(e, sys)

class CustomData:

    def __init__(
        self,
        Age,
        Gender,
        Tenure,
        Usage_Frequency,
        Support_Calls,
        Payment_Delay,
        Subscription_Type,
        Contract_Length,
        Total_Spend,
        Last_Interaction
    ):
        self.Age = Age

        self.Gender = Gender

        self.Tenure = Tenure

        self.Usage_Frequency = Usage_Frequency

        self.Support_Calls = Support_Calls

        self.Payment_Delay = Payment_Delay

        self.Subscription_Type = Subscription_Type

        self.Contract_Length = Contract_Length

        self.Total_Spend = Total_Spend

        self.Last_Interaction = Last_Interaction

    def get_data_as_dataframe(self):

        try:

            custom_data_input_dict = {

                "Age": [self.Age],

                "Gender": [self.Gender],

                "Tenure": [self.Tenure],

                "Usage Frequency": [
                    self.Usage_Frequency
                ],

                "Support Calls": [
                    self.Support_Calls
                ],

                "Payment Delay": [
                    self.Payment_Delay
                ],

                "Subscription Type": [
                    self.Subscription_Type
                ],

                "Contract Length": [
                    self.Contract_Length
                ],

                "Total Spend": [
                    self.Total_Spend
                ],

                "Last Interaction": [
                    self.Last_Interaction
                ]

            }

            return pd.DataFrame(
                custom_data_input_dict
            )

        except Exception as e:

            raise CustomException(e, sys)