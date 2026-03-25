# Real-Time Face Detection using YOLOv3

## 📌 Overview
This project implements a real-time face detection system based on YOLOv3.  
It is capable of processing video streams with approximately **16 FPS**, achieving a balance between speed and accuracy.

## 🚀 Features
- Real-time face detection
- YOLOv3-based model
- Optimized inference pipeline
- Video stream processing

## 🛠️ Tech Stack
- Python
- OpenCV (DNN module)
- NumPy

## 📂 Project Structure
.
├── All_Face_Recognition.py   # Main detection pipeline
├── model/                   # YOLOv3 weights & config (not included)
└── README.md

## ▶️ How to Run

1. Install dependencies:
pip install opencv-python numpy

2.	Prepare YOLOv3 model files:

	•	yolov3.weights
	•	yolov3.cfg

3.	Run:
python All_Face_Recognition.py

📊 Performance
	•	~16 FPS on standard hardware

📌 Notes
	•	Model weights are not included due to size limitations
	•	You can download YOLOv3 weights from the official source

📬 Contact

Feel free to connect for collaboration or discussion.
