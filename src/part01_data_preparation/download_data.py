import sys
from pathlib import Path
import requests

# Add base directory to python path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.settings import RAW_CSV_PATH, DATASET_YEAR

def download_chicago_crimes():
    if RAW_CSV_PATH.exists() and RAW_CSV_PATH.stat().st_size > 0:
        print(f"Dataset already exists at {RAW_CSV_PATH}. Skipping download.")
        return
        
    print(f"Starting download of Chicago Crimes dataset for the year {DATASET_YEAR}...")
    
    # We will use the Socrata SODA API CSV endpoint to fetch the dataset directly
    # Using $limit=300000 to fetch all records for the single year 2024 (approx 200k-250k)
    url = f"https://data.cityofchicago.org/resource/ijzp-q8t2.csv?year={DATASET_YEAR}&$limit=300000"
    
    print(f"Requesting data from: {url}")
    try:
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()
        
        # Ensure raw directory exists
        RAW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        
        # Write to file with progress indication
        bytes_written = 0
        chunk_size = 1024 * 1024  # 1 MB chunks
        
        with open(RAW_CSV_PATH, 'wb') as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bytes_written += len(chunk)
                    print(f"Downloaded {bytes_written / (1024 * 1024):.2f} MB...", end='\r')
        
        print(f"\nDownload completed successfully! File saved to: {RAW_CSV_PATH}")
        print(f"Total size: {bytes_written / (1024 * 1024):.2f} MB")
        
    except requests.exceptions.RequestException as e:
        print(f"\nError downloading dataset: {e}")
        print("Please check your internet connection or the Socrata API status.")
        sys.exit(1)

if __name__ == "__main__":
    download_chicago_crimes()
