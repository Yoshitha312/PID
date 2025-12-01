from datasets import load_dataset
import pandas as pd
import os

    # Load the dataset
dataset = load_dataset("deepset/prompt-injections")
    
   
train_df = pd.DataFrame(dataset['train'])
  
    # Save to CSV for inspection
os.makedirs('data', exist_ok=True)
train_df.to_csv('data/deepset_prompt_injections.csv', index=False)
    