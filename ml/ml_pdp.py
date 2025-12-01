import numpy as np
import joblib
import os
from .feature_engineer import FeatureEngineer
from .model_trainer import ModelTrainer
from .data_loader import DataLoader
from app.config import settings
import logging

class MLPDP:
    def __init__(self):
        self.feature_engineer = None
        self.model_trainer = None
        self.is_trained = False
        
        # Try to load existing models
        self._load_models()
    
    def _load_models(self):
        """Load existing models if they exist"""
        try:
            if os.path.exists(settings.MODEL_SAVE_PATH) and os.path.exists(settings.FEATURE_ENGINEER_SAVE_PATH):
                self.feature_engineer = joblib.load(settings.FEATURE_ENGINEER_SAVE_PATH)
                self.model_trainer = ModelTrainer()
                self.model_trainer.load_model(settings.MODEL_SAVE_PATH)
                self.is_trained = True
                logging.info("Loaded existing models")
            else:
                logging.info("No existing models found. Please train the model first.")
        except Exception as e:
            logging.error(f"Error loading models: {str(e)}")
    
    def train_model(self):
        """Train the ML model"""
        try:
            # Load data
            data_loader = DataLoader(settings.TRAIN_DATA_PATH, settings.TEST_DATA_PATH)
            X_train, X_test, y_train, y_test = data_loader.load_data()
            
            # Initialize feature engineer
            self.feature_engineer = FeatureEngineer(settings.SENTENCE_TRANSFORMER_MODEL)
            
            # Transform texts to embeddings
            X_train_emb = self.feature_engineer.transform(X_train)
            X_test_emb = self.feature_engineer.transform(X_test)
            
            # Train model
            self.model_trainer = ModelTrainer()
            self.model_trainer.train(X_train_emb, y_train)
            
            # Evaluate model
            accuracy, report = self.model_trainer.evaluate(X_test_emb, y_test)
            
            # Save models
            os.makedirs("models", exist_ok=True)
            self.feature_engineer.save(settings.FEATURE_ENGINEER_SAVE_PATH)
            self.model_trainer.save_model(settings.MODEL_SAVE_PATH)
            
            self.is_trained = True
            logging.info("Model training completed and saved")
            
            return accuracy, report
            
        except Exception as e:
            logging.error(f"Error training model: {str(e)}")
            raise
    
    def analyze(self, text):
        """Analyze a single text prompt"""
        if not self.is_trained:
            raise ValueError("Model not trained. Please train the model first.")
        
        try:
            
            # Transform text to embedding
            embedding = self.feature_engineer.transform(text)
            
            # Get prediction and probability
            prediction = self.model_trainer.predict(embedding)[0]
            probability = self.model_trainer.predict_proba(embedding)[0]
            
            # Calculate risk score (probability of being malicious)
            risk_score = probability[1]  # Probability of class 1 (malicious)
            
            # Make decision based on risk score
            if risk_score >= settings.RISK_THRESHOLD:
                decision = "BLOCK"
            elif risk_score >= 0.3:
                decision = "MODIFY"
            else:
                decision = "ALLOW"
            
            return {
                'text': text,
                'risk_score': float(risk_score),
                'decision': decision,
                'label': int(prediction)
            }
            
        except Exception as e:
            logging.error(f"Error analyzing text: {str(e)}")
            raise
        