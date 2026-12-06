import platform
import sys
from pathlib import Path
import torch
import torchvision
import ultralytics
import yaml

print("Python version:", sys.version)
print("Python interpreter:", sys.executable)
print("Computer architecture:", platform.machine())
print("Project directory:", Path(__file__).resolve().parent)

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("Ultralytics version:", ultralytics.__version__)
print("PyYAML version:", yaml.__version__)

print("Apple GPU support built:", torch.backends.mps.is_built())
print("Apple GPU available:", torch.backends.mps.is_available())