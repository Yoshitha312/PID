from sentence_transformers import SentenceTransformer
import numpy as np
import joblib

class FeatureEngineer:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
    
    def transform(self, texts):
        """Convert texts to embeddings using sentence transformers"""
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(texts)
        return embeddings
    
    def save(self, path):
        """Save the feature engineer"""
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path):
        """Load the feature engineer"""
        return joblib.load(path)


#without logging

"""from sentence_transformers import SentenceTransformer
import numpy as np
import joblib
import logging

class FeatureEngineer:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
    
    def transform(self, texts):
        #Convert texts to embeddings
        try:
            if isinstance(texts, str):
                texts = [texts]
            
            embeddings = self.model.encode(texts)
            return embeddings
        except Exception as e:
            logging.error(f"Error in feature engineering: {str(e)}")
            raise
    
    def save(self, path):
        #Save the feature engineer
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path):
        #Load the feature engineer
        return joblib.load(path)

        """