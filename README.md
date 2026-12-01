# Real-Time Person Detection & Multi-Object Tracking (YOLO11s + ByteTrack + TensorRT)

An end-to-end computer vision pipeline for real-time pedestrian detection and multi-object tracking on RGB video streams. Engineered for high spatial precision on crowded urban scenes, resilience to occlusions and lighting shifts, low false-positive rates on complex person-free backgrounds, and real-time GPU deployment.

![Tracking Demo Preview](outputs/figures/tracking_demo.gif)

---

## Key Highlights & Performance

* **Target-Distance Precision:** Achieves **0.8974 Precision** and **0.8315 mAP@50** (`0.8513 mAP@50` post-export) on large-scale pedestrians (`> 96×96` px) across unseen test sequences.
* **Background Robustness:** Evaluated against 250 person-free COCO frames containing distracting objects (mannequins, animals, furniture, vehicles), maintaining **0 false alarms on 74.0%** of negative frames (`0.316 FP/frame`).
* **Real-Time Throughput:** Full detection + ByteTrack association + trajectory rendering runs at **35–55 FPS** on Full HD (`1920×1080`) video at `960×960` network input resolution.
* **TensorRT FP16 Optimization:** Exported to ONNX (`opset 18`, `onnxslim`), quantized via `onnxconverter-common`, and compiled to **NVIDIA TensorRT 11.5 FP16** (`13.11 ms` latency, **76.31 FPS**, **221 MB VRAM** footprint), preserving `99.9%` of FP32 `mAP@50`.

---

## Repository Structure

```text
person_tracking/
├── configs/
│   ├── dataset.yaml               # YOLO single-class dataset configuration (nc=1: person)
│   └── bytetrack.yaml             # Tuned ByteTrack association & Kalman filter parameters
├── data/
│   └── samples/
│       ├── mot17_08_crosswalk.mp4         # Unseen 10s crowded crosswalk test clip (MOT17-08)
│       └── mot17_11_street.mp4            # Unseen 10s pedestrian street test clip (MOT17-11)
├── models/
│   └── best.pt                    # Fine-tuned YOLO11s weights (960px input resolution)
├── outputs/
│   ├── figures/
│   │   ├── tracking_demo.gif              # Animated real-time ByteTrack demonstration
│   │   ├── train_results.png              # Training & validation loss/metric curves
│   │   ├── train_PR_curve.png             # Validation Precision-Recall curve
│   │   ├── train_F1_curve.png             # Validation F1-confidence curve
│   │   ├── train_confusion_matrix.png     # Validation confusion matrix
│   │   ├── test_metrics_by_size.png       # Test set Precision/Recall/mAP@50 by COCO size buckets
│   │   └── optimization_benchmark.png     # PyTorch vs. ONNX Runtime vs. TensorRT comparison
│   ├── videos/
│   │   ├── mot17_08_crosswalk_tracked.mp4 # Annotated H.264 output for MOT17-08 crosswalk
│   │   └── mot17_11_street_tracked.mp4    # Annotated H.264 output for MOT17-11 street
│   ├── test_evaluation.json               # Detailed test evaluation metrics & negative-frame stats
│   └── optimization_benchmark.json        # Latency, FPS, VRAM, and accuracy benchmark logs
├── src/
│   ├── prepare_data.py            # Sequence-level MOT17 + COCO dataset builder (leak-free)
│   ├── augmentations.py           # Custom Albumentations pipeline for lighting/blur/occlusions
│   ├── train.py                   # Custom YOLO11s trainer integrating Albumentations
│   ├── evaluate.py                # COCO-size breakdown & negative-frame FP evaluator
│   ├── track_video.py             # Real-time video inference, ByteTrack & trajectory HUD
│   └── benchmark.py               # ONNX / TensorRT export & pre/post-optimization validation
├── requirements.txt
└── README.md
```

---

## 1. Dataset Engineering & Custom Augmentations

### Leak-Free Sequence-Level Splitting (`src/prepare_data.py`)
To prevent spatial and temporal data leakage, train/validation/test splits were constructed strictly **by video sequence** rather than random frame sampling:
* **Positive Sequences (MOT17):** 7 pedestrian scenes (`1920×1080` and `640×480`), filtered at `visibility >= 0.25` to exclude fully occluded ground-truth boxes.
* **Hard Negative Samples (COCO val2017):** 500 person-free images (250 in `train`, 250 in `test`) featuring complex urban and indoor scenes to penalize false positives on human-like silhouettes.

| Split | Source Sequences | Total Frames | Positive (MOT17) | Negative (COCO) | Annotated Persons |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Train** | `MOT17-02, 04, 09, 10` + COCO | 943 | 693 | 250 | 8,614 |
| **Val** | `MOT17-05` | 279 | 279 | 0 | 1,583 |
| **Test** | `MOT17-11, 13` + COCO | 800 | 550 | 250 | 5,862 |

### Domain-Specific Augmentations (`src/augmentations.py`)
Custom pixel-level transformations via **Albumentations** are injected directly into the `DetectionTrainer` pipeline alongside YOLO's geometric transforms:
* **Illumination & Contrast Shift (`RandomBrightnessContrast`, `CLAHE`):** Simulates harsh sunlight, deep building shadows, and low-contrast overcast conditions.
* **Camera Motion & Sensor Artifacts (`MotionBlur`, `GaussianBlur`, `GaussNoise`):** Accounts for handheld/vehicle-mounted camera shake and high-ISO sensor noise.
* **Partial Crowd Occlusions (`CoarseDropout`, `Mosaic=0.8`, `RandomErasing=0.4`):** Trains the detector to localize pedestrians partially obstructed by poles, vehicles, or other people.

---

## 2. Model Architecture & Training (`src/train.py`)

* **Architecture:** `YOLO11s` (`100` fused layers, `9.41M` parameters, `48.5 GFLOPs` at `960×960`, single class `person`).
* **Training Setup:** `35` epochs, `AdamW` optimizer (`lr0=0.001`, cosine learning rate decay), `batch=8`, `close_mosaic=10` (disabling mosaic for the final 10 epochs to refine bounding-box alignment on uncropped full frames).
* **Validation Progression (`MOT17-05`):** Upgrading input resolution from `640px` to `960px` boosted `mAP@50-95` from `0.466` to **`0.507`** (`mAP@50 = 0.826`, `Precision = 0.868`, `Recall = 0.742`), yielding tighter bounding boxes critical for stable ID tracking.

![Training Curves](outputs/figures/train_results.png)

---

## 3. Test Set Validation & Error Analysis (`src/evaluate.py`)

Evaluated on **800 unseen test frames** (`MOT17-11`, `MOT17-13`, and 250 negative COCO frames) at operating confidence threshold `conf = 0.35` and `IoU = 0.50`:

| Object Size Category (COCO Area) | Ground Truth Count | Precision | Recall | mAP@50 |
| :--- | :---: | :---: | :---: | :---: |
| **All Objects** | 5,862 | 0.8735 | 0.3840 | 0.4339 |
| **Small (`< 32×32` px)** | 430 | 0.0000 | 0.0000 | 0.0099 |
| **Medium (`32×32 .. 96×96` px)** | 2,992 | 0.7650 | 0.1153 | 0.1550 |
| **Large (`> 96×96` px)** | 2,440 | **0.8974** | **0.7811** | **0.8315** |

![Test Metrics by Size](outputs/figures/test_metrics_by_size.png)

### False-Positive Evaluation on Person-Free Frames (COCO)
* **Clean Frames (0 False Positives):** **185 / 250 (74.0%)**
* **Frames with False Alarms:** 65 / 250 (26.0%) — **79 total false boxes** (`0.316 FP/frame` at `conf >= 0.35`).

### Engineering Error Analysis
1. **Strong Operational Range (`Large`):** For pedestrians at standard surveillance/street distances (`> 96×96` px), the detector achieves **89.74% Precision** and **83.15% mAP@50**.
2. **Root Causes of `Small` / `Medium` Recall Drop:**
   * *Camera Viewpoint Domain Shift (`MOT17-13`):* Unlike the eye-level training sequences, `MOT17-13` is recorded from an elevated bus-mounted camera overlooking a distant intersection, introducing 3,422 small/medium distant silhouettes.
   * *Input Downscaling Factor:* Resizing `1920×1080` frames to `960×540` reduces bounding-box pixel area by **4×**. A `32×32` px object shrinks to `16×16` px (2×2 grid cells on the finest `P3/8` detection head), reaching the physical resolution limit of single-pass inference.
   * *Future Improvement Path:* Incorporating **SAHI (Slicing Aided Hyper Inference)** for high-altitude cameras would recover small-object recall without retraining.

---

## 4. Video Tracking Pipeline (`src/track_video.py`, `configs/bytetrack.yaml`)

The real-time inference pipeline couples `YOLO11s` with **ByteTrack**:
* **Two-Stage Association:** High-confidence detections (`track_high_thresh=0.45`) establish primary trajectories, while low-confidence detections (`track_low_thresh=0.15`) recover occluded pedestrians without spawning false tracks (`new_track_thresh=0.50`).
* **Occlusion Memory:** A 45-frame Kalman filter buffer (`track_buffer=45`, `1.5s` at 30 FPS) preserves track identities during brief crossings.
* **End-to-End Video Throughput:** Processes 900 Full HD frames (`MOT17-11`) at **53.33 FPS** (`18.75 ms/frame`), rendering bounding boxes, confidence scores, unique track IDs, 25-frame motion trails, and a live telemetry HUD.

---

## 5. Model Optimization & Pre/Post Benchmark (`src/benchmark.py`)

Evaluated on an **NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM, Ampere `sm_86`)** and **AMD Ryzen 7 7735HS** across all 800 test frames at `imgsz=960`:

| Inference Backend | Device | Model Size | Latency | Throughput | mAP@50 (All) | mAP@50 (Large) | Precision (All) | Recall (All) | Negative FP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch (`best.pt`)** | RTX 3050 GPU | 18.32 MB | 24.69 ms | 40.49 FPS | 0.4339 | 0.8315 | 0.8735 | 0.3840 | 79 |
| **ONNX Runtime (`best.onnx`)** | Ryzen 7 CPU | 36.37 MB | 236.73 ms | 4.22 FPS | 0.4462 | 0.8513 | 0.8837 | 0.4004 | 74 |
| **ONNX Runtime (`best.onnx`)** | RTX 3050 GPU | 36.37 MB | 35.21 ms | 28.40 FPS | 0.4462 | 0.8513 | 0.8836 | 0.4002 | 74 |
| **TensorRT 11.5 FP32 (`best.engine`)** | RTX 3050 GPU | 232.96 MB | 24.38 ms | 41.01 FPS | 0.4462 | 0.8513 | 0.8837 | 0.4004 | 74 |
| **TensorRT 11.5 FP16 (`best_fp16.engine`)** | RTX 3050 GPU | 184.71 MB | **13.11 ms** | **76.31 FPS** | **0.4458** | **0.8435** | **0.8840** | **0.3990** | **73** |

![Optimization Benchmark](outputs/figures/optimization_benchmark.png)

### Key Takeaways
- **18.1× Speedup over CPU & 2.7× over ONNX GPU:** Compiling the strongly-typed FP16 ONNX graph (`onnxconverter-common` with `keep_io_types=True`) into a TensorRT 11.5 engine unlocks Ampere Tensor Cores, cutting pure inference latency from `236.73 ms` (CPU) and `35.21 ms` (ONNX CUDA) down to **`13.11 ms` (`76.31 FPS`)** while reducing TensorRT VRAM allocation from `310 MB` (FP32) to **`221 MB` (FP16)**.
- **Near-Zero Accuracy Degradation:** FP16 quantization preserves `99.9%` of FP32 detection accuracy (`0.4458` vs. `0.4462` `mAP@50`) and achieves the lowest false-positive count (**73** across 250 hard negative frames).

---

## 6. Quickstart & Reproduction

### Demo Videos & Quick Inference
Pre-rendered H.264 tracking results are available directly in the repository for instant browser playback, alongside raw 10-second unseen `MOT17` test clips in `data/samples/`:

- **Crosswalk Crowd (`MOT17-08`):** [Raw Input](data/samples/mot17_08_crosswalk.mp4) | [Tracked Output](outputs/videos/mot17_08_crosswalk_tracked.mp4)
- **Pedestrian Street (`MOT17-11`):** [Raw Input](data/samples/mot17_11_street.mp4) | [Tracked Output](outputs/videos/mot17_11_street_tracked.mp4)

To reproduce the tracking output locally using the included `YOLO11s` weights (`models/best.pt`):

```bash
python3 src/track_video.py \
  --weights models/best.pt \
  --source data/samples/mot17_08_crosswalk.mp4 \
  --output outputs/videos/custom_tracked.mp4
```

### Environment Setup
```bash
git clone https://github.com/ZakharKovalchuk/person_tracking.git
cd person_tracking
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run Pipeline Stages
```bash
# 1. Download and build leak-free MOT17 + COCO dataset
python3 src/prepare_data.py

# 2. Train YOLO11s detector at 960px with custom Albumentations
python3 src/train.py

# 3. Evaluate test metrics by object size and negative COCO frames
python3 src/evaluate.py

# 4. Run real-time detection + ByteTrack on video
python3 src/track_video.py --weights models/best.pt --source data/samples/mot17_08_crosswalk.mp4 --output outputs/videos/mot17_08_crosswalk_tracked.mp4

# 5. Export to ONNX / TensorRT and run pre/post optimization benchmark
python3 src/benchmark.py
```
