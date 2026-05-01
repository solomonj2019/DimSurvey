import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import zipfile
from PIL import Image
from run_experiments import run_estimation
import matplotlib.pyplot as plt

DATASET = "jangedoo/utkface-new" #https://www.kaggle.com/datasets/jangedoo/utkface-new
DATA_DIR = "faces_data/utkface"
IMG_SIZE = (64, 64)

#loading, save and preprocessing code is mostly Claude but carefully validated
def download_utkface(dest="faces_data"):
    os.makedirs(dest, exist_ok=True)
    os.system(f"kaggle datasets download -d {DATASET} -p {dest}")
    zip_path = os.path.join(dest, "utkface-new.zip")
    if os.path.exists(zip_path):
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(dest)
        os.remove(zip_path)
        print("Done.")


def load_faces(data_dir, img_size=IMG_SIZE, grayscale=True, N=None):
    paths = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                paths.append(os.path.join(root, fname))

    if N is not None:
        paths = paths[:N]

    imgs = []
    for p in paths:
        try:
            img = Image.open(p)
            img = img.convert('L') if grayscale else img.convert('RGB') #convert to greyscale
            img = img.resize(img_size) #reshape to 64 x 64
            imgs.append(np.array(img, dtype=np.float32).flatten()) #4096 vector
        except Exception:
            continue

    X = np.stack(imgs)
    X /= 255.0 #normalize
    return X


if __name__ == "__main__":
    DOWNLOAD = False
    
    if DOWNLOAD:
        print("DOWNLOADING UTK FACES DS")
        download_utkface()

    X = load_faces(DATA_DIR, img_size=IMG_SIZE, grayscale=True, N=7000)
    print(f"Loaded {X.shape[0]} images, ambient dim = {X.shape[1]}")

    #remove duplicates, for some reason tehre were duplicate images
    n_before = len(X)
    X = np.unique(X, axis=0)
    print(f"after duplicates removed: {X.shape[0]}/{n_before} rows kept")

    #show one face 
    # plt.imshow(X[100].reshape(IMG_SIZE), cmap='gray')
    # plt.axis('off')
    # plt.show()
    
    #run estimates like before
    methods = ['danco', 'lpca', 'levina-bickel', 'twonn', 'mind', 'fisher', 'smae']
    k = 15 #10

    results = {}
    for m in methods:
        est = run_estimation(m,  X, k=k)
        results[m] = est
        print(f"{m}: {est:.3f}")


