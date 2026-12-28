"""
MNIST Data Preprocessing Script
Downloads MNIST dataset using PyTorch
Saves it in binary format 

PyTorch     ML Framework
Torchvision PyTorch Library for Computer Vision
Datasets    Torchvision Module for managing datasets. Includes reference ones like MNIST, CIFAR, Fashion-MNIST, etc.
"""


import os
import shutil
import numpy as np
from torchvision import datasets
# from torchvision import transforms

# If it doesn't already exist, creates a data/ directory to save the MNIST dataset files
SAVE_DIR = "data"
os.makedirs(SAVE_DIR, exist_ok=True)

# Transform to convert PIL images to tensors
# transform = transforms.Compose([transforms.ToTensor()])

# Download MNIST dataset (70.000 28x28 b/w images with labels) using PyTorch's Torchvision method datasets.MNIST()
# The Torchvision dataset module is called datasets but it is not Hugging Face's datasets library
mnist_train = datasets.MNIST(root="./data", train=True, download=True)     # Download MNIST train dataset
mnist_test = datasets.MNIST(root="./data", train=False, download=True)     # Download MNIST test dataset
# mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)     # Download MNIST train dataset
# mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)     # Download MNIST test dataset



# Extract and normalize image data (28x28 pixels flattened to 784)
# Normalize pixel values from [0, 255] to [0.0, 1.0]
# Min-Max normalization: Rescales all values linearly to the [0, 1] range, keeping their exact relative distances
# x' = (x - x min)/(x max - x min)
X_train = mnist_train.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
y_train = mnist_train.targets.numpy().astype(np.int32)
X_test = mnist_test.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
y_test = mnist_test.targets.numpy().astype(np.int32)

# Save data and labels to binary files for fast loading
X_train.tofile(os.path.join(SAVE_DIR, "X_train.bin"))
y_train.tofile(os.path.join(SAVE_DIR, "y_train.bin"))
X_test.tofile(os.path.join(SAVE_DIR, "X_test.bin"))
y_test.tofile(os.path.join(SAVE_DIR, "y_test.bin"))

# Write metadata file with dataset information
with open(os.path.join(SAVE_DIR, "metadata.txt"), "w") as f:
    f.write(f"Training samples: {X_train.shape[0]}\n")
    f.write(f"Test samples: {X_test.shape[0]}\n")
    f.write(f"Input dimensions: {X_train.shape[1]}\n")
    f.write(f"Number of classes: {len(np.unique(y_train))}\n")

# Clean up temporary directories created by torchvision
"""
if os.path.exists("mnist_data"):
    shutil.rmtree("mnist_data")
    print("Removed mnist_data directory")
"""
    

if os.path.exists(os.path.join(SAVE_DIR, "MNIST")):
    shutil.rmtree(os.path.join(SAVE_DIR, "MNIST"))
    print("Removed MNIST raw data directory")

print("MNIST dataset has been downloaded and saved in binary format in data/ directory.")
