# ============================================================
# R13B-Resume-Fix — Restore Exact OpenCV Version
# ============================================================

import sys
import subprocess

# Remove conflicting OpenCV packages
subprocess.check_call([
    sys.executable, "-m", "pip", "uninstall", "-y",
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless"
])

# Install the original OpenCV version
subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    "--no-deps",
    "--force-reinstall",
    "opencv-python-headless==5.1.0.95"
])

# Verify in a fresh Python process
subprocess.check_call([
    sys.executable, "-c",
    "import cv2; print('OpenCV restored:', cv2.__version__); "
    "assert cv2.__version__ == '5.1.0'"
])

print("\nOpenCV compatibility restored.")
print("Saved predictions remain unchanged.")
print("Restart the Colab session before proceeding.")