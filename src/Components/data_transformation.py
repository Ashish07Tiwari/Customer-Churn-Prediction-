import os
import sys
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from dataclasses import dataclass

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass 
class DataTransformerConfig:
    preprocessor_obj_file_path = os.path.join('artifacts', 'preprocessor.pkl')
    iqr_bound_file_path = os.path.join('artifacts', 'iqr_bound.pkl')
    features_names_file_path = os.path.join('artifacts', 'feature_names.pkl')

class DataTransformer:
    def __init__(self):
        self.transformer_config = DataTransformerConfig()

    def remove_outliers(self, X_train, X_test, numerical_cols):
        try:
            logging.info("Starting the IQR based outlier handling")

            X_train = X_train.copy()
            X_test = X_test.copy()

            iqr_bound = {}

            for col in numerical_cols:

                Q1 = X_train[col].quantile(0.25)
                Q3 = X_train[col].quantile(0.75)

                IQR = Q3 - Q1

                lower_limit = Q1 - 1.5 * IQR
                upper_limit = Q3 + 1.5 * IQR

                iqr_bound[col] = (
                    lower_limit,
                    upper_limit
                )

                X_train[col] = X_train[col].clip(
                    lower=lower_limit,
                    upper=upper_limit
                )

                X_test[col] = X_test[col].clip(
                    lower=lower_limit,
                    upper=upper_limit
                )
            logging.info("IQR based outlier hanling completed")

            return X_train, X_test, iqr_bound
        except Exception as e:
            raise CustomException(e, sys)

    def get_data_transformer_object(self):
        try:
            numerical_cols = [
                'Age',
                'Tenure',
                'Usage Frequency',
                'Support Calls',
                'Payment Delay',
                'Total Spend',
                'Last Interaction'
            ]

            categorical_cols = [
                'Gender',
                'Subscription Type',
                'Contract Length'
            ]

            logging.info(f"Numerical columns: {numerical_cols}")
            logging.info(f"Categorical columns: {categorical_cols}")

            encoder_transformer = ColumnTransformer([
                ('encoder', OneHotEncoder(sparse_output= False, handle_unknown= 'ignore'), categorical_cols)
            ], remainder= 'passthrough', verbose_feature_names_out= False)

            encoder_transformer.set_output(transform= 'pandas')

            logging.info('OneHotEncoder transformer created')

            return encoder_transformer
        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformer(self, train_path, test_path):
        try:
            logging.info('Reading train and test datasets')
            train_dataset = pd.read_csv(train_path)
            test_dataset = pd.read_csv(test_path)
            target_column_name = 'Churn'

            input_feature_train = train_dataset.drop(columns= [target_column_name])
            target_feature_train = train_dataset[target_column_name]

            input_feature_test = test_dataset.drop(columns= [target_column_name])
            target_feature_test = test_dataset[target_column_name]

            if 'CustomerID' in input_feature_train.columns:

                logging.info(
                    "Removing CustomerID column"
                )

                input_feature_train = (
                    input_feature_train.drop(
                        columns=['CustomerID']
                    )
                )

                input_feature_test = (
                    input_feature_test.drop(
                        columns=['CustomerID']
                    )
                )

            logging.info(
                "Removing rows containing missing values"
            )

            train_mask = (
                input_feature_train.notna().all(axis=1)
                & target_feature_train.notna()
            )

            test_mask = (
                input_feature_test.notna().all(axis=1)
                & target_feature_test.notna()
            )

            input_feature_train = (
                input_feature_train.loc[train_mask]
            )

            target_feature_train = (
                target_feature_train.loc[train_mask]
            )

            input_feature_test = (
                input_feature_test.loc[test_mask]
            )

            target_feature_test = (
                target_feature_test.loc[test_mask]
            )

            numerical_cols = [
                'Age',
                'Tenure',
                'Usage Frequency',
                'Support Calls',
                'Payment Delay',
                'Total Spend',
                'Last Interaction'
            ]

            input_feature_train, input_feature_test, iqr_bound = self.remove_outliers(input_feature_train,input_feature_test, numerical_cols)

            logging.info("Obtaining preprocessor object")

            preprocessor_obj = self.get_data_transformer_object()

            logging.info('Fitting the encoder on training data')

            input_feature_train = preprocessor_obj.fit_transform(input_feature_train)

            logging.info('Transforming test data')
            input_feature_test = preprocessor_obj.transform(input_feature_test)

            logging.info('Applying StandardScaler')
            scaler = StandardScaler()
            input_feature_train = scaler.fit_transform(input_feature_train)
            input_feature_test = scaler.transform(input_feature_test)

            feature_names = preprocessor_obj.get_feature_names_out()

            logging.info('Saving preprocessing artifacts')

            save_object(
                file_path=self.transformer_config
                .preprocessor_obj_file_path,
                obj={
                    "encoder": preprocessor_obj,
                    "scaler": scaler
                }
            )

            save_object(
                file_path=self.transformer_config
                .iqr_bound_file_path,
                obj=iqr_bound
            )

            save_object(
                file_path=self.transformer_config
                .features_names_file_path,
                obj=list(feature_names)
            )

            train_arr = np.c_[
                input_feature_train,
                np.array(target_feature_train)
            ]

            test_arr = np.c_[
                input_feature_test,
                np.array(target_feature_test)
            ]

            return (
                train_arr,
                test_arr,
                self.transformer_config.preprocessor_obj_file_path
            )
        except Exception as e:
            raise CustomException(e, sys)