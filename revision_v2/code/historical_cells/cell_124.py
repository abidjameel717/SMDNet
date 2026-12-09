# ============================================================
# R13B-Resume-Fix — OpenCV Compatibility Diagnosis
# ============================================================

import cv2
import sys
import subprocess
import importlib.metadata as metadata

print("Current OpenCV:", cv2.__version__)
print("OpenCV location:", cv2.__file__)
print("Python:", sys.version)

packages = [
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless"
]

print("\nInstalled OpenCV packages:")

for package in packages:
    try:
        print(package, ":", metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package, ": Not installed")

print("\nAvailable OpenCV versions:")

subprocess.run([
    sys.executable, "-m", "pip",
    "index", "versions", "opencv-python"
])

subprocess.run([
    sys.executable, "-m", "pip",
    "index", "versions", "opencv-python-headless"
])

print("\nNo packages modified.")
print("Saved predictions preserved.")