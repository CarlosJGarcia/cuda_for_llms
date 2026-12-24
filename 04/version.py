# Shows the versions of OS, Python, libraries, SDKs and other components used by the book

import datasets
import tiktoken
import numpy as np
import pandas as pd
import sys, platform


# import torch

os_info = platform.freedesktop_os_release()
ubuntu_version = os_info.get("PRETTY_NAME", "Linux")

print(f"\nOS: {ubuntu_version}")
print(f"Python: {sys.version_info.major}.{sys.version_info.minor}")
print(f"NumPy library: {np.__version__}")
print(f"Pandas library: {pd.__version__}")
print(f"Tiktoken library: {tiktoken.__version__}")
print(f"Datasets library: {datasets.__version__}\n")






