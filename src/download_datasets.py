import os
from pathlib import Path
from dotenv import load_dotenv
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Cargar variables ANTES de importar kaggle
env_path = Path(__file__).resolve().parent.parent / '.env'
load_dotenv(dotenv_path=env_path)

if "KAGGLE_API_TOKEN" in os.environ:
    pass

try:
    import kaggle
except Exception as e:
    logging.error(f"Failed to import Kaggle. Error: {e}")

def download_datasets():
    """Download and unzip the required FER datasets from Kaggle."""

    datasets = {
        "FER-2013": "msambare/fer2013",
        "CK+": "shawon10/ckplus",
        "AffectNet": "mstjebashazida/affectnet",
        "RAF-DB": "shuvoalok/raf-db-dataset",
        "KDEF": "msrlab/kdef-dataset"
    }

    base_data_dir = Path(__file__).resolve().parent.parent / 'data'
    base_data_dir.mkdir(parents=True, exist_ok=True)

    for name, kaggle_path in datasets.items():
        dataset_dir = base_data_dir / name
        
        # Check if directory already exists and is not empty
        if dataset_dir.exists() and any(dataset_dir.iterdir()):
            logging.info(f"[{name}] Dataset already exists at {dataset_dir}. Skipping download.")
            continue
            
        logging.info(f"[{name}] Starting download from {kaggle_path}...")
        try:
            # We create the directory for extraction
            dataset_dir.mkdir(parents=True, exist_ok=True)
            
            # Use Kaggle API to download and unzip
            kaggle.api.dataset_download_files(
                dataset=kaggle_path,
                path=str(dataset_dir),
                unzip=True,
                quiet=False
            )
            logging.info(f"[{name}] Download and extraction completed successfully.")
            
        except Exception as e:
            logging.error(f"[{name}] An unexpected error occurred: {e}")
            if dataset_dir.exists() and not any(dataset_dir.iterdir()):
                dataset_dir.rmdir()

if __name__ == "__main__":
    logging.info("Starting Dataset Download Pipeline...")
    download_datasets()
    logging.info("Pipeline Execution Finished.")
