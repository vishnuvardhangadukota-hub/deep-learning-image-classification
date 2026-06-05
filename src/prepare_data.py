import os
import shutil
import random

def split_data():
    random.seed(42) # Set seed for reproducibility
    raw_dir = "data/raw/cats_and_dogs_filtered"
    processed_dir = "data/processed"
    
    # Define source paths
    cats_sources = [
        os.path.join(raw_dir, "train", "cats"),
        os.path.join(raw_dir, "validation", "cats")
    ]
    dogs_sources = [
        os.path.join(raw_dir, "train", "dogs"),
        os.path.join(raw_dir, "validation", "dogs")
    ]
    
    # Collect all image files
    all_cats = []
    for src in cats_sources:
        if os.path.exists(src):
            for f in os.listdir(src):
                if f.endswith('.jpg') or f.endswith('.jpeg') or f.endswith('.png'):
                    all_cats.append(os.path.join(src, f))
                    
    all_dogs = []
    for src in dogs_sources:
        if os.path.exists(src):
            for f in os.listdir(src):
                if f.endswith('.jpg') or f.endswith('.jpeg') or f.endswith('.png'):
                    all_dogs.append(os.path.join(src, f))
                    
    print(f"Total cats found: {len(all_cats)}")
    print(f"Total dogs found: {len(all_dogs)}")
    
    # Shuffle lists
    random.shuffle(all_cats)
    random.shuffle(all_dogs)
    
    # Calculate split sizes
    train_pct = 0.70
    val_pct = 0.15
    # test_pct is the rest (0.15)
    
    num_cats_train = int(len(all_cats) * train_pct)
    num_cats_val = int(len(all_cats) * val_pct)
    
    num_dogs_train = int(len(all_dogs) * train_pct)
    num_dogs_val = int(len(all_dogs) * val_pct)
    
    # Splits for cats
    cats_train = all_cats[:num_cats_train]
    cats_val = all_cats[num_cats_train:num_cats_train + num_cats_val]
    cats_test = all_cats[num_cats_train + num_cats_val:]
    
    # Splits for dogs
    dogs_train = all_dogs[:num_dogs_train]
    dogs_val = all_dogs[num_dogs_train:num_dogs_train + num_dogs_val]
    dogs_test = all_dogs[num_dogs_train + num_dogs_val:]
    
    # Target directories
    splits = {
        'train': {'cats': cats_train, 'dogs': dogs_train},
        'val': {'cats': cats_val, 'dogs': dogs_val},
        'test': {'cats': cats_test, 'dogs': dogs_test}
    }
    
    # Copy files to destination
    for split_name, categories in splits.items():
        for category_name, file_list in categories.items():
            dest_folder = os.path.join(processed_dir, split_name, category_name)
            
            # Clear directory if exists to start clean
            if os.path.exists(dest_folder):
                shutil.rmtree(dest_folder)
            os.makedirs(dest_folder, exist_ok=True)
            
            print(f"Copying {len(file_list)} files to {dest_folder}...")
            for fpath in file_list:
                shutil.copy(fpath, dest_folder)
                
    print("Dataset splitting complete.")

if __name__ == "__main__":
    split_data()
