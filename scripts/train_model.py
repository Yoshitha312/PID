
import sys
import os


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    """Train the ML model for the ML-PDP"""
    try:
        from ml.ml_pdp import MLPDP
        
        # Initialize ML-PDP
        ml_pdp = MLPDP()
        
        # Start training process
        accuracy, report = ml_pdp.train_model()
        
      
        print(f"Model Accuracy: {accuracy:.4f}")
        print(f" Classification Report:\n{report}")
        
    except Exception as e:
        print(f" Training failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()


""""
import sys
import os
import logging

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('training.log')
    ]
)

logger = logging.getLogger(__name__)

def main():
    ##Train the ML model
    logger.info("Starting model training...")
    
    try:
        from ml.ml_pdp import MLPDP
        
        logger.info("Initializing MLPDP...")
        ml_pdp = MLPDP()
        
        logger.info("Starting model training process...")
        accuracy, report = ml_pdp.train_model()
        
        logger.info(f"Training completed successfully!")
        logger.info(f"Model Accuracy: {accuracy:.4f}")
        logger.info(f"Classification Report:\n{report}")
        
        print(f"\n🎉 Training completed successfully!")
        print(f"📊 Model Accuracy: {accuracy:.4f}")
        print(f"📋 Classification Report:\n{report}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        print(f"❌ Training failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()

    """