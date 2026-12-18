# Pothole Detection & Avoidance System

A real-time pothole detection, obstacle-aware decision, and voice-guidance prototype built with **YOLOv11** (`ultralytics`), **OpenCV**, **ultrasonic sensor fusion**, and **offline text-to-speech** (`pyttsx3`).

---

## What Was Done in This Project

### 1. Dataset Preparation ([`prepare_dataset.py`](prepare_dataset.py), [`data.yaml`](data.yaml))
- Converted Pascal VOC `.xml` annotations into YOLO `.txt` bounding box labels (single class `0: pothole`), skipping entries with missing filenames, missing images, or empty annotations.
- Split the dataset reproducibly (`random.seed(42)`) into **80% train / 10% val / 10% test** inside `dataset/`:
  - **Train**: 535 images, 532 labels (includes 3 unlabeled background/negative images—`negative_face`, `negative_floor`, `negative_hole`—to reduce false positives)
  - **Validation**: 66 images, 66 labels
  - **Test**: 67 images, 67 labels
- Configured [`data.yaml`](data.yaml) to point to `dataset/` with `train`, `val`, and `test` splits.

### 2. Model Training & Evaluation (`runs/detect/`)
- Started from pretrained [`yolo11n.pt`](yolo11n.pt) and ran initial 1-epoch sanity checks (`runs/detect/train`, `runs/detect/train-2`).
- Trained for 50 epochs (`runs/detect/train-3`), ran validation (`runs/detect/val`), and ran inference on the 67 test images (`runs/detect/predict`).
- Added 3 negative/background samples (`negative_face`, `negative_floor`, `negative_hole`, tested in `runs/detect/predict-2`) and retrained for 50 epochs (`runs/detect/train-4`) with:
  - `imgsz: 640`, `batch: 8`, `epochs: 50`, `patience: 15`, `amp: false`, `device: '0'`
- **Final weights**: `runs/detect/train-4/weights/best.pt` (and `last.pt`).
- **Epoch 50 metrics** (from `runs/detect/train-4/results.csv`):
  - **Precision (B)**: `0.860`
  - **Recall (B)**: `0.705`
  - **mAP@50 (B)**: `0.827`
  - **mAP@50-95 (B)**: `0.526`

### 3. Detection, Decision Engine & Voice Integration
Built step-by-step scripts progressing from single-image testing to live multi-sensor fusion:

1. **[`pathole_direction.py`](pathole_direction.py)** — Runs inference on [`pathole_test.jpg`](pathole_test.jpg) (`conf=0.5`), selects the highest-confidence pothole, and classifies its horizontal position into `LEFT`, `CENTER`, or `RIGHT` based on frame thirds.
2. **[`pathole_live.py`](pathole_live.py)** — Live webcam (`cv2.VideoCapture(0)`) pothole detection (`conf=0.7`) that overlays bounding boxes, direction, confidence, and basic visual warnings (`SLOW DOWN - PATHOLE AHEAD`, `AVOID LEFT`, `AVOID RIGHT`).
3. **[`pathole_decision.py`](pathole_decision.py)** — Fuses image detection on [`pathole_test.jpg`](pathole_test.jpg) (`conf=0.7`) with 4 ultrasonic distance values (`front, left, right, back` in cm) read from `C:\Users\sharu\Downloads\app\data.txt`, using a `SAFE_DISTANCE = 30` cm clearance rule to output navigation decisions (`CONTINUE`, `MOVE LEFT`, `MOVE RIGHT`, or `STOP`).
4. **[`pathole_voice.py`](pathole_voice.py)** — Standalone `pyttsx3` text-to-speech test (`rate=150`, `volume=1.0`) for spoken navigation prompts.
5. **[`pathole_fusion_live.py`](pathole_fusion_live.py)** — Complete real-time fusion loop combining:
   - Live webcam YOLOv11 detection (`runs/detect/train-4/weights/best.pt`, `conf=0.7`, `device=0`)
   - Real-time ultrasonic sensor polling (`C:\Users\sharu\Downloads\app\data.txt`, `SAFE_DISTANCE = 30` cm)
   - Avoidance decision engine (picks the clearer side when a pothole is centered, checks the opposite side when a pothole is on the left/right, or issues a `STOP` warning if blocked)
   - Change-triggered `pyttsx3` voice alerts (speaks only when the alert message changes)
   - OpenCV HUD displaying bounding boxes, sensor distances (`Front`, `Left`, `Right`), and the active `Decision`

---

## Project Structure

```text
patholedetection/
├── dataset/                  # Prepared YOLO dataset (images & labels: train/val/test)
├── raw_data/                 # Raw data directory
├── runs/detect/              # YOLO training, validation, and prediction outputs
│   └── train-4/weights/      # Final trained model weights (best.pt, last.pt)
├── weights/                  # Weights directory
├── venv/                     # Python virtual environment
├── data.yaml                 # YOLO dataset configuration (class 0: pothole)
├── yolo11n.pt                # Base YOLOv11 nano pretrained weights
├── pathole_test.jpg          # Sample test image
├── prepare_dataset.py        # Pascal VOC XML -> YOLO converter & 80/10/10 splitter
├── pathole_direction.py      # Single-image pothole direction classifier
├── pathole_live.py           # Real-time webcam pothole detection
├── pathole_decision.py       # Single-image + ultrasonic sensor decision test
├── pathole_voice.py          # Offline TTS voice alert test
└── pathole_fusion_live.py    # Full live webcam + ultrasonic + voice fusion system
```

---

## Running the Project

Activate the virtual environment and run any of the scripts from the project root:

```powershell
.\venv\Scripts\Activate.ps1
```

- **Run full live fusion system** (webcam + ultrasonic file + voice alerts):
  ```powershell
  python pathole_fusion_live.py
  ```
- **Run webcam pothole detection only**:
  ```powershell
  python pathole_live.py
  ```
- **Run single-image direction or decision tests**:
  ```powershell
  python pathole_direction.py
  python pathole_decision.py
  ```
- **Test voice output**:
  ```powershell
  python pathole_voice.py
  ```

Press **`q`** in the OpenCV window to stop the live camera scripts.

> **Notes:**
> - Inference scripts specify `device=0` (CUDA GPU) and load `runs/detect/train-4/weights/best.pt`.
> - `pathole_decision.py` and `pathole_fusion_live.py` expect `C:\Users\sharu\Downloads\app\data.txt` to contain four comma-separated distances in centimeters (`front,left,right,back`).
