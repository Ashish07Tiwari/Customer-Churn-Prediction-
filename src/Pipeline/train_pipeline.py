from src.Components.data_ingestion import DataIngestion
from src.Components.data_transformation import DataTransformer
from src.Components.model_trainer import ModelTrain

obj = DataIngestion()
train_data, test_data = obj.initiate_data_ingestion()

data_transformation = DataTransformer()
train_arr, test_arr, _ = data_transformation.initiate_data_transformer(train_data, test_data)

model_trainer = ModelTrain()
print(model_trainer.initiate_model_trainer(train_arr, test_arr))