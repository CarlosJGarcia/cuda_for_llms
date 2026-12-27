# Shows the versions of OS, Python, libraries, SDKs and other components used by the book

import torch
import datasets
import tiktoken
import numpy as np
import pandas as pd
import sys, platform

os_info = platform.freedesktop_os_release()
ubuntu_version = os_info.get("PRETTY_NAME", "Linux")

print(f"\nOS: {ubuntu_version}")
print(f"Python: {sys.version_info.major}.{sys.version_info.minor}")
print(f"NumPy library: {np.__version__}")
print(f"Pandas library: {pd.__version__}")
print(f"PyTorch framework:", torch.__version__)                                  # PyTorch is more a Framework than just a Library
print("CUDA enabled:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA Compute Platform:", torch.version.cuda)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
else:
    print(f"CUDA not available, using CPU.") 
print(f"Tiktoken library: {tiktoken.__version__}")
print(f"Datasets library: {datasets.__version__}")
print("Todo bien :-)\n")










