import pandas as pd
from sklearn.model_selection import train_test_split

class DataLoader:
    def __init__(self, train_path, test_path):
        self.train_path = train_path
        self.test_path = test_path
    
    def load_data(self):
        """Load and prepare dataset from single Hugging Face CSV file"""
        # Load the single Hugging Face dataset file
        df = pd.read_csv(self.train_path)
        
        # Verify required columns exist
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("Dataset must contain 'text' and 'label' columns")
        
        # Split features and labels
        texts = df['text'].tolist()
        labels = df['label'].tolist()
        
        # Split into train and test (80-20 split)
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        return X_train, X_test, y_train, y_test





"""#with logging, load and prepare dataset from single Hugging Face CSV file
import pandas as pd
from sklearn.model_selection import train_test_split
import logging

class DataLoader:
    def __init__(self, train_path, test_path):
        self.train_path = train_path  # "data/deepset_prompt_injections.csv"
        self.test_path = test_path    # "data/deepset_prompt_injections.csv" (same file)
    
    def load_data(self):
        #Load and prepare dataset from single Hugging Face CSV file
        try:
            # Load the single Hugging Face dataset file
            # Both train_path and test_path point to the same file
            df = pd.read_csv(self.train_path)
            
            logging.info(f"Loaded dataset: {len(df)} total samples")
            logging.info(f"Dataset columns: {df.columns.tolist()}")
            
            # Verify required columns exist
            if 'text' not in df.columns or 'label' not in df.columns:
                raise ValueError("Dataset must contain 'text' and 'label' columns")
            
            # Split features and labels
            texts = df['text'].tolist()
            labels = df['label'].tolist()
            
            # Show class distribution
            safe_count = labels.count(0)
            risky_count = labels.count(1)
            logging.info(f"Safe prompts (0): {safe_count}")
            logging.info(f"Risky prompts (1): {risky_count}")
            
            # Split into train and test (80-20 split)
            X_train, X_test, y_train, y_test = train_test_split(
                texts, 
                labels, 
                test_size=0.2, 
                random_state=42, 
                stratify=labels  # Maintain class distribution
            )
            
            logging.info(f"Training set: {len(X_train)} samples")
            logging.info(f"Test set: {len(X_test)} samples")
            
            # Show sample of data for verification
            logging.info("Sample training data:")
            for i in range(min(3, len(X_train))):
                logging.info(f"  {i+1}. '{X_train[i][:50]}...' -> Label: {y_train[i]}")
            
            return X_train, X_test, y_train, y_test
            
        except FileNotFoundError:
            logging.error(f"Dataset file not found: {self.train_path}")
            logging.error("Please ensure deepset_prompt_injections.csv is in the data/ directory")
            raise
        except Exception as e:
            logging.error(f"Error loading data: {str(e)}")
            raise
    """