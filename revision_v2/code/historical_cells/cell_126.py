import cv2
import torch
import torchaudio

print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Torchaudio:", torchaudio.__version__)
print("GPU:", torch.cuda.get_device_name(0))

assert cv2.__version__ == "5.1.0"

print("\nOPENCV COMPATIBILITY PASSED")