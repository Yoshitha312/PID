from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import numpy as np

class ModelTrainer:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=5
        )
    
    def train(self, X_train, y_train):
        """Train the Random Forest model"""
        self.model.fit(X_train, y_train)
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        return accuracy, report
    
    def save_model(self, path):
        """Save trained model"""
        joblib.dump(self.model, path)
    
    def load_model(self, path):
        """Load trained model"""
        self.model = joblib.load(path)


"""from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import logging
import numpy as np

class ModelTrainer:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=5
        )
    
    def train(self, X_train, y_train):
        #Train the Random Forest model
        try:
            self.model.fit(X_train, y_train)
            logging.info("Model training completed")
        except Exception as e:
            logging.error(f"Error training model: {str(e)}")
            raise
    
    def predict(self, X):
        #Make predictions
        return self.model.predict(X)
    
    def predict_proba(self, X):
        #Get prediction probabilities
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        #Evaluate model performance
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        logging.info(f"Model Accuracy: {accuracy:.4f}")
        logging.info(f"Classification Report:\n{report}")
        
        return accuracy, report
    
    def save_model(self, path):
        #Save trained model
        joblib.dump(self.model, path)
    
    def load_model(self, path):
        #Load trained model
        self.model = joblib.load(path)
        """