"""
Helper script to download and prepare FER2013 dataset.

FER2013 (Facial Expression Recognition 2013) contains 35,887 grayscale 48x48 images
of faces labeled with 7 emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.

This dataset is commonly used for facial expression recognition and emotion detection.
"""

import os
import sys

def download_fer2013_manual_instructions():
    """Print manual download instructions."""
    print("\n" + "="*70)
    print("FER2013 Dataset Download Instructions")
    print("="*70)
    print("\nOption 1: Manual Download (Recommended)")
    print("-" * 70)
    print("1. Visit: https://www.kaggle.com/datasets/msambare/fer2013")
    print("2. Click 'Download' (you may need to sign in/create a Kaggle account)")
    print("3. Extract the downloaded archive")
    print("4. Place 'fer2013.csv' in: ./data/fer2013/fer2013.csv")
    print("\nOption 2: Using Kaggle API")
    print("-" * 70)
    print("1. Install kagglehub: pip install kagglehub")
    print("2. Set up Kaggle API credentials:")
    print("   - Go to https://www.kaggle.com/settings/account")
    print("   - Click 'Create New Token' to download kaggle.json")
    print("   - Place it at ~/.kaggle/kaggle.json (Linux/Mac)")
    print("   - Or at C:\\Users\\<username>\\.kaggle\\kaggle.json (Windows)")
    print("3. Run this script again")
    print("="*70 + "\n")


def download_fer2013_auto():
    """Attempt automatic download using kagglehub."""
    try:
        import kagglehub
        
        print("Downloading FER2013 dataset from Kaggle...")
        print("This may take a few minutes...\n")
        
        # Download dataset
        path = kagglehub.dataset_download("msambare/fer2013")
        
        print(f"\n✓ Dataset downloaded successfully!")
        print(f"Location: {path}")
        
        # Try to find the CSV file
        csv_files = []
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))
        
        if csv_files:
            print(f"\nFound CSV file(s):")
            for csv_file in csv_files:
                print(f"  - {csv_file}")
        
        return True
        
    except ImportError:
        print("❌ kagglehub not installed")
        print("Install it with: pip install kagglehub")
        return False
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("\nThis might be due to:")
        print("  - Missing Kaggle API credentials")
        print("  - Network issues")
        print("  - Kaggle API rate limits")
        return False


def check_fer2013_exists(data_dir='./data'):
    """Check if FER2013 is already downloaded."""
    possible_paths = [
        os.path.join(data_dir, 'fer2013.csv'),
        os.path.join(data_dir, 'fer2013', 'fer2013.csv'),
        os.path.join(data_dir, 'FER2013', 'fer2013.csv'),
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✓ FER2013 dataset found at: {path}")
            
            # Check file size
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  File size: {size_mb:.2f} MB")
            
            if size_mb < 10:
                print("  ⚠ Warning: File seems too small, might be corrupted")
            
            return True
    
    return False


def main():
    print("\n" + "="*70)
    print("FER2013 Dataset Setup")
    print("="*70)
    
    # Check if already exists
    if check_fer2013_exists():
        print("\n✓ Dataset is ready to use!")
        print("\nYou can now run experiments:")
        print("  python run_experiment.py --dataset fer2013 --subset-size 3000 --iterations 30")
        return
    
    print("\n❌ FER2013 dataset not found locally")
    
    # Ask user preference
    print("\nHow would you like to proceed?")
    print("1. Automatic download (requires kagglehub and Kaggle API)")
    print("2. Show manual download instructions")
    print("3. Exit")
    
    choice = input("\nEnter your choice (1/2/3): ").strip()
    
    if choice == '1':
        success = download_fer2013_auto()
        if not success:
            print("\nAutomatic download failed. Showing manual instructions...")
            download_fer2013_manual_instructions()
    elif choice == '2':
        download_fer2013_manual_instructions()
    else:
        print("Exiting...")
        return
    
    print("\nDataset Information:")
    print("-" * 70)
    print("Name:        FER2013 (Facial Expression Recognition)")
    print("Images:      35,887 grayscale 48x48 face images")
    print("Classes:     7 emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)")
    print("Train/Test:  ~28,709 training / ~7,178 test images")
    print("Task:        Multi-class classification")
    print("Source:      Kaggle - https://www.kaggle.com/datasets/msambare/fer2013")
    print("="*70)


if __name__ == '__main__':
    main()
