# Live Face Recognition in Python

Real-time face verification using OpenCV and DeepFace with a webcam feed.
The system compares a live camera frame against a reference image and displays
MATCH / NO MATCH in real time.

## Features
- Real-time webcam face verification
- DeepFace (VGG-Face) embedding comparison
- Multithreaded inference for smoother video feed
- macOS compatible (AVFoundation backend)
- Simple MATCH / NO MATCH overlay

## Tech Stack
- Python
- OpenCV
- DeepFace
- TensorFlow / Keras

## Setup
```bash
git clone https://github.com/yourusername/Live-Face-Recognition-in-Python.git
cd Live-Face-Recognition-in-Python
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
