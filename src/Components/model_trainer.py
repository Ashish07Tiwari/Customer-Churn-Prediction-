import os
import sys
from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class ModelTrainConfig:
    trained_model_path = os.path.join('artifacts', 'model.pkl')
    shap_background_path = os.path.join('artifacts', 'shap_background.pkl')

class ModelTrain:
    def __init__(self):
        self.model_trainer_config = ModelTrainConfig()

    def initiate_model_trainer(self, train_arr, test_arr):
        try:
            logging.info('Starting Random Forest Model Training')

            X_train = train_arr[:, :-1]
            y_train = train_arr[:, -1]
            X_test = test_arr[:, :-1]
            y_test = test_arr[:, -1]

            logging.info(f"X_train shape : {X_train.shape}")
            logging.info(f"X_test shape: {X_test.shape}")

            model = RandomForestClassifier()

            logging.info("Random Forest model created successfully")

            model.fit(X_train, y_train)
            logging.info("Random Forest model trained successfully")

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            y_test_proba = model.predict_proba(X_test)[:, 1]

            accuracy = accuracy_score(y_test, y_test_pred)
            precision = precision_score(y_test, y_test_pred)
            recall = recall_score(y_test, y_test_pred)
            f1 = f1_score(y_test, y_test_pred)

            logging.info(f"Accuracy: {accuracy:.4f}")
            logging.info(f"Precision: {precision:.4f}")
            logging.info(f"Recall: {recall:.4f}")
            logging.info(f"F1 Score: {f1:.4f}")

            shap_background = X_train[:100]
            save_object( 
                file_path= self.model_trainer_config.trained_model_path, 
                obj=model 
            ) 
            logging.info( "Random Forest model saved successfully" )

            save_object(
                file_path= self.model_trainer_config.shap_background_path,
                obj= shap_background
            )           
            return { 
                "accuracy": accuracy, 
                "precision": precision, 
                "recall": recall, 
                "f1_score": f1
            }
        except Exception as e:
            raise CustomException(e, sys)