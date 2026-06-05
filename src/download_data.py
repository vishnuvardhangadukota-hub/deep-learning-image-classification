import os
import urllib.request
import zipfile

def download_and_extract():
    dest_dir = "data/raw"
    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, "cats_and_dogs_filtered.zip")
    extract_path = os.path.join(dest_dir, "cats_and_dogs_filtered")

    urls = [
        "https://download.mlcc.google.com/mledu-datasets/cats_and_dogs_filtered.zip",
        "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"
    ]
    
    if not os.path.exists(zip_path):
        success = False
        for url in urls:
            print(f"Trying to download dataset from {url}...")
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}
            )
            try:
                with urllib.request.urlopen(req) as response, open(zip_path, 'wb') as out_file:
                    import shutil
                    shutil.copyfileobj(response, out_file)
                print("Download complete.")
                success = True
                break
            except Exception as e:
                print(f"Failed to download from {url}: {e}")
        
        if not success:
            raise Exception("Failed to download from all candidate URLs.")
    else:
        print("Dataset zip already exists.")

    if not os.path.exists(extract_path):
        print(f"Extracting dataset to {dest_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
        print("Extraction complete.")
    else:
        print("Dataset already extracted.")

if __name__ == "__main__":
    download_and_extract()
