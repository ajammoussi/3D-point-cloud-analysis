import os
import wget
import zipfile
import shutil

def download_and_extract(url, dest_folder, zip_name="temp.zip"):
    """
    Downloads a zip from url to dest_folder and extracts it.
    """
    # Create the destination folder if it doesn't exist
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
        print(f"Created directory: {dest_folder}")
    else:
        print(f"Directory {dest_folder} already exists. Checking content...")
        if len(os.listdir(dest_folder)) > 0:
            print("❌ Folder not empty. Assuming data exists. Skipping download.")
            return

    zip_path = os.path.join(dest_folder, zip_name)
    
    print(f"⬇️  Downloading from {url}...")
    try:
        # wget.download returns the filename, but we want to force the path
        wget.download(url, out=zip_path)
        print(f"\n📦 Unzipping to {dest_folder}...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_folder)
            
        # Cleanup zip
        os.remove(zip_path)
        print("✅ Done!")
        
    except Exception as e:
        print(f"\n❌ Error during download/extraction: {e}")
        # Cleanup partial
        if os.path.exists(zip_path):
            os.remove(zip_path)

def download_modelnet40(root_path="."):
    print("--- ModelNet40 ---")
    # Link provided: Kaggle direct download
    url = "https://www.kaggle.com/api/v1/datasets/download/balraj98/modelnet40-princeton-3d-object-dataset"
    target_dir = os.path.join(root_path, "data", "ModelNet40")
    download_and_extract(url, target_dir, "modelnet40.zip")

def download_shapenet(root_path="."):
    print("--- ShapeNet ---")
    # Link provided: Kaggle direct download
    url = "https://www.kaggle.com/api/v1/datasets/download/mitkir/shapenet"
    # Simplified Name: data/ShapeNet
    target_dir = os.path.join(root_path, "data", "ShapeNet")
    download_and_extract(url, target_dir, "shapenet.zip")

if __name__ == "__main__":
    # Assumes running from project root
    download_modelnet40(".")
    download_shapenet(".")
