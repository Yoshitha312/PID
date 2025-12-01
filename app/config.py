import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    # Model paths
    MODEL_SAVE_PATH = "models/random_forest_model.joblib"
    FEATURE_ENGINEER_SAVE_PATH = "models/feature_engineer.joblib"
    
    # Data paths 
    TRAIN_DATA_PATH =  "data/deepset_prompt_injections.csv" 
    TEST_DATA_PATH =  "data/deepset_prompt_injections.csv"    
    
    # ML settings
    RISK_THRESHOLD = 0.8
    SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
    
    # API settings
    API_HOST = "0.0.0.0"
    API_PORT = 8080

settings = Settings()