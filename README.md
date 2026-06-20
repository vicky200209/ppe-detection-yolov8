# PPE Detection — YOLOv8

A computer vision model that detects Personal Protective Equipment (PPE) compliance and violations in images — hardhats, safety vests, masks — using a custom-trained YOLOv8 model. Includes an interactive Streamlit demo for testing detections on your own images.

![App home screen](screenshots/app-home.png)

### Example detection

![Detection result](screenshots/detection-result.png)

On this test image, the model found **23 detections**, flagged **11 violations**, and correctly marked the site as **UNSAFE**.

---

## What it does

Upload an image and the model detects:

- ✅ **Compliant**: Hardhat, Mask, Safety Vest, Person
- ❌ **Violations**: NO-Hardhat, NO-Mask, NO-Safety Vest

Each detection is drawn on the image with a bounding box, class label, and confidence score.

---

## Demo

Run the Streamlit app locally to upload an image and see live detection results:

```bash
streamlit run app_streamlit.py
```

---

## Model Performance

Trained for 50 epochs on a custom PPE dataset (collected from multiple sources).

| Metric | Score |
|---|---|
| Precision | 85.1% |
| Recall | 66.6% |
| mAP@50 | 72.6% |
| mAP@50-95 | 41.7% |

Training curves and evaluation charts are in [`training_results/`](./training_results), including the confusion matrix and precision/recall curves.

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/vicky200209/ppe-detection-yolov8.git
cd ppe-detection-yolov8
```

### 2. Set up the environment

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app_streamlit.py
```

Open the local URL Streamlit prints in your terminal (usually `http://localhost:8501`) and upload an image — detection runs automatically.

---

## Project Structure

```
ppe-detection-yolov8/
├── app_streamlit.py        # Streamlit demo app
├── weights/
│   └── best.pt              # Trained YOLOv8 model weights
├── data.yaml                 # Dataset/class config used for training
├── training_results/         # Training & evaluation charts (confusion matrix, PR curves, etc.)
├── screenshots/               # App screenshots used in this README
└── requirements.txt
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Model | YOLOv8 (Ultralytics) |
| Demo UI | Streamlit |
| Image processing | OpenCV, Pillow |

---

## Dataset

The training dataset was collected from multiple sources and is not included in this repo. `data.yaml` shows the class structure used.

To retrain on your own data:

```bash
python -c "from ultralytics import YOLO; model = YOLO('yolov8n.pt'); model.train(data='data.yaml', epochs=50)"
```
