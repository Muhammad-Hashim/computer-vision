# 05-Production

Production-oriented computer-vision systems live here. This section is for projects that include training pipelines, APIs, model serving, Docker, deployment, monitoring, testing, and MLOps concerns.

## Current Projects

- [production-computer-vision-with-pytorch](./production-computer-vision-with-pytorch/README.md)  
  Production-focused PyTorch computer-vision project material and system ideas.
Yes. I searched again, this time with a much stricter filter.

## Notebook Files

Project notebooks in this folder follow the naming pattern `NN-project-name.ipynb`.

I would **not** call a notebook that trains YOLO for 20 minutes a “production project.” For this second set of 50, I prioritized projects that expose you to the surrounding engineering system: dataset creation, custom loaders, annotation, evaluation, experiment tracking, inference pipelines, APIs, GPU serving, video processing, tracking, edge deployment, ONNX/TensorRT/OpenVINO, Docker, CI/CD, or MLOps. That is the material that connects CV research to software engineering. PyTorch-based ecosystems such as Detectron2 and MMDetection are especially valuable because they are designed around extensible research pipelines rather than only calling `model.train()`. ([GitHub][1])

# Production Computer Vision with PyTorch

## Another 50 serious projects

I would treat this as the course **after** your first 50.

---

# Phase 1 — Detection Engineering & Research

## Projects 51–60

These teach you how modern object-detection systems are actually structured.

| #      | Production project                      | Stack                          | What you should extract from it                                                                                                                               |
| ------ | --------------------------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **51** | **RF-DETR custom production detector**  | RF-DETR, PyTorch, Roboflow     | Dataset → training → evaluation → deployment; useful modern transformer detector rather than another basic YOLO demo. ([YouTube][2])                          |
| **52** | **YOLO11 custom detection pipeline**    | Ultralytics, PyTorch, Roboflow | Find data, label it, train, validate and deploy a custom detector. ([YouTube][3])                                                                             |
| **53** | **RT-DETR custom detector**             | RT-DETR, PyTorch               | Train a real-time detection transformer on your own dataset and understand transformer-based real-time detection. ([YouTube][4])                              |
| **54** | **DETR research implementation**        | PyTorch Lightning, DETR, COCO  | Custom COCO dataset, `DataLoader`, Lightning module, training, inference and evaluation. This is particularly useful for research engineering. ([YouTube][5]) |
| **55** | **RTMDet with MMDetection**             | PyTorch, MMDetection, RTMDet   | Configuration-driven training and the OpenMMLab approach to reproducible detection experiments. ([YouTube][6])                                                |
| **56** | **Detectron2 custom detection system**  | PyTorch, Detectron2            | Register datasets, configure models, fine-tune, evaluate and work with a research-oriented vision framework. ([YouTube][7])                                   |
| **57** | **DINOv2 custom object detection**      | DINOv2, PyTorch                | Use foundation-model representations for downstream detection and learn modern feature-backbone workflows. ([YouTube][8])                                     |
| **58** | **YOLOv12 custom vision application**   | Ultralytics, PyTorch           | Architecture → fine-tuning → application-level inference rather than merely pretrained detection. ([YouTube][9])                                              |
| **59** | **YOLOv9 custom detector**              | PyTorch, YOLOv9                | Dataset preparation, training and custom inference with another generation of YOLO. ([YouTube][10])                                                           |
| **60** | **Dataset-to-model detection pipeline** | YOLO, PyTorch, Label Studio    | Gather images → annotate → export → train → run inference. Excellent practice for the data side of production CV. ([YouTube][11])                             |

### What Phase 1 should teach you

Do not merely learn:

```text
model.train()
```

Understand:

```text
Raw Images
    ↓
Data Collection
    ↓
Annotation
    ↓
Dataset Version
    ↓
Train / Val / Test Split
    ↓
Custom Dataset / DataLoader
    ↓
Augmentation
    ↓
Model
    ↓
Training
    ↓
Checkpointing
    ↓
Evaluation
    ↓
Error Analysis
    ↓
Inference Pipeline
```

That pipeline matters more than memorizing ten YOLO versions.

---

# Phase 2 — Production Segmentation & Foundation Models

## Projects 61–70

### 61. YOLO11 Instance-Segmentation System

Build a custom instance-segmentation model, including GPU training and custom data rather than simply running a pretrained model. ([YouTube][12])

**Research:**

* polygon annotations
* object masks
* IoU
* mask AP
* detection vs segmentation
* GPU memory requirements
* inference visualization

**Stack:** PyTorch + Ultralytics + OpenCV.

---

### 62. SegFormer Custom Segmentation

Train SegFormer on custom data using **PyTorch Lightning**. ([YouTube][13])

This is worth doing after U-Net because you can compare:

```text
CNN segmentation
      vs
Transformer segmentation
```

Measure:

* IoU
* Dice
* latency
* VRAM
* parameter count
* per-class accuracy

---

### 63. Fine-Tune SAM on Your Own Dataset

Rather than just prompting SAM, fine-tune it for a domain-specific segmentation task. ([YouTube][14])

Possible domain:

> manufacturing defect segmentation

or:

> satellite-building segmentation.

---

### 64. Fine-Tune SAM 2.1

Take the same idea into a newer SAM pipeline and investigate fine-tuning and inference behavior. ([YouTube][15])

Research:

```text
Base SAM
vs
fine-tuned SAM

Accuracy
Latency
Memory
Domain generalization
```

---

### 65. Automatic Annotation with Grounding DINO + SAM

This is one of the projects I particularly recommend.

Instead of:

```text
Human manually labels
10,000 images
```

build:

```text
Raw Images
      ↓
Grounding DINO
      ↓
Candidate Objects
      ↓
SAM
      ↓
Masks
      ↓
Human Verification
      ↓
Training Dataset
```

The tutorial demonstrates Grounding DINO + SAM for accelerating annotation. ([YouTube][16])

This resembles an actual ML data-engineering problem.

---

### 66. Grounded SAM 2 Auto-Labeling Pipeline

Build the next version of that data pipeline using SAM 2-based automatic annotation. ([YouTube][17])

Research:

* confidence thresholds
* noisy labels
* human-in-the-loop correction
* annotation cost
* auto-label precision/recall

---

### 67. Person Instance Segmentation

Train a custom person-segmentation model rather than using COCO weights unchanged. ([YouTube][18])

Extend it into:

> Person Privacy System

```text
Camera
 ↓
Person segmentation
 ↓
Face/body masks
 ↓
Selective blur
 ↓
Output video
```

---

### 68. Custom YOLOv8 Instance Segmentation

The tutorial includes custom annotation and conversion into the YOLO segmentation format. ([YouTube][19])

Study the **data format itself**, not just training.

---

### 69. Geospatial Building Segmentation

Use PyTorch/DeepLabV3-style semantic segmentation against aerial/geospatial imagery. ([YouTube][20])

This teaches a very different domain:

* huge images
* tiling
* geospatial rasters
* masks
* patch inference
* image stitching

---

### 70. Production-Structured PyTorch U-Net

Use a tutorial that emphasizes training, testing, inference and project organization around a PyTorch segmentation model. ([YouTube][21])

Then restructure it as:

```text
segmentation/
├── configs/
├── datasets/
├── models/
├── losses/
├── metrics/
├── training/
├── inference/
├── tests/
└── scripts/
```

---

# Phase 3 — Video Analytics & Multi-Object Systems

## Projects 71–80

This phase is particularly useful for moving from “ML developer” toward **Computer Vision Engineer**.

### 71. Tennis Analytics Platform

Build the full tennis-analysis system.

The tutorial combines machine learning, deep learning and computer vision rather than demonstrating one isolated model. ([YouTube][22])

Architecture:

```text
Match Video
    ↓
Player Detector
    ↓
Ball Detector
    ↓
Tracking
    ↓
Court Keypoints
    ↓
Coordinate Transformation
    ↓
Speed / Distance
    ↓
Statistics
    ↓
Visualization
```

**One of the strongest portfolio projects in this list.**

---

### 72. Football Match Analysis Platform

Build player/ball tracking and derive football analytics from video. ([YouTube][23])

Research:

* player detection
* ball detection
* tracking
* team assignment
* interpolation
* camera movement
* speed
* distance

---

### 73. YOLO11 Football Analytics

Use a newer pipeline to detect and track players, referees and the ball throughout a match. ([YouTube][24])

Turn it into an actual service:

```text
POST /matches

video.mp4
   ↓
job queue
   ↓
GPU worker
   ↓
analysis
   ↓
JSON statistics
   ↓
processed video
```

---

### 74. Football Player Tracking with ByteTrack

Combine detector + ByteTrack for persistent player identities. ([YouTube][25])

Study:

```text
Detection != Tracking
```

You need:

```text
Detection
    ↓
Motion prediction
    ↓
Association
    ↓
Track lifecycle
    ↓
Persistent IDs
```

---

### 75. Cricket Bowling Pose Analytics

Fine-tune YOLO pose on custom cricket keypoints and build a custom wrist-trail inference pipeline. ([YouTube][26])

Then calculate:

* elbow angle
* wrist path
* shoulder rotation
* bowling phase
* frame-to-frame motion

Excellent blend of CV + geometry.

---

### 76. Intelligent Traffic Analytics

Build speed tracking and heatmaps using YOLO segmentation and video analytics. ([YouTube][27])

Production extension:

```text
RTSP Camera
 ↓
Detector
 ↓
Tracker
 ↓
Perspective calibration
 ↓
Speed estimation
 ↓
Lane analytics
 ↓
Database
 ↓
Dashboard
```

---

### 77. Vehicle Detection and Counting

Build vehicle detection/counting and then add tracking and speed estimation. ([YouTube][28])

Do not stop at drawing boxes.

Store:

```text
track_id
vehicle_type
timestamp
direction
lane
speed
confidence
```

in PostgreSQL.

---

### 78. Shopping-Mall People Analytics

Build a pedestrian/foot-traffic counting system. ([YouTube][29])

Extend it into:

* entrance count
* exit count
* occupancy
* dwell time
* congestion alerts

This becomes a real retail-analytics backend.

---

### 79. Automatic Number Plate Recognition

Build:

```text
Vehicle
 ↓
Plate Detector
 ↓
Plate Crop
 ↓
Pre-processing
 ↓
EasyOCR
 ↓
Text Cleanup
 ↓
Database
```

The tutorial combines YOLOv8 and EasyOCR for ANPR. ([YouTube][30])

Production research should include OCR confidence, duplicate detections and temporal voting.

---

### 80. Retail Shelf Product Detection

Train a retail-product detection system against shelf imagery. ([YouTube][31])

Eventually make it:

```text
Shelf image
 ↓
Product detection
 ↓
SKU recognition
 ↓
Planogram comparison
 ↓
Missing items
 ↓
Stock alert
```

That is commercially meaningful CV.

---

# Phase 4 — Safety, Tracking, Pose & Industrial Systems

## Projects 81–90

### 81. Industrial Helmet/Safety Detection

There is a complete end-to-end helmet-detection implementation using PyTorch. ([YouTube][32])

Upgrade it to:

> Industrial Safety Monitoring Platform

Detect:

* person
* helmet
* vest
* gloves
* restricted zones

Then implement business rules:

```python
if person_inside_danger_zone and not helmet:
    create_violation()
```

The interesting part is no longer YOLO. It is the **rule engine around the model**.

---

### 82. Driver Drowsiness Detection

Fine-tune a custom YOLO/PyTorch detector for drowsiness states. ([YouTube][33])

Production improvements:

* temporal smoothing
* false-alert suppression
* alarm cooldown
* face visibility state
* event persistence

---

### 83. DeepSORT + TorchVision Tracking System

Use TorchVision detection combined with DeepSORT rather than treating tracking as a black box. ([YouTube][34])

Learn:

* embeddings
* Re-ID
* cosine distance
* Kalman filtering
* data association

---

### 84. YOLO11 + DeepSORT Video Platform

A tutorial covers YOLO11/YOLO10 detection integrated with DeepSORT and full Python code. ([YouTube][35])

Use it to compare:

```text
ByteTrack
DeepSORT
BoT-SORT
```

under occlusion.

---

### 85. FairMOT Detection + Re-Identification

FairMOT combines detection and Re-ID in the tracking pipeline. ([YouTube][36])

This is a good research exercise because identity preservation is a different problem from detecting an object in each frame.

---

### 86. Custom Keypoint Detection with Detectron2

Train keypoint detection on your own dataset using Detectron2. ([YouTube][37])

This forces you to understand:

* keypoint annotation
* visibility states
* skeleton definitions
* coordinate error
* pose evaluation

---

### 87. Custom YOLO Pose Model

Train pose/keypoint detection against custom data rather than using pretrained human pose. ([YouTube][38])

Possible production version:

> Worker Posture Risk Detection.

---

### 88. Industrial Anomaly Detection

There is a dedicated PyTorch computer-vision anomaly-detection project series focused on detecting and classifying defects. ([YouTube][39])

Build:

```text
Normal training images
        ↓
Feature extractor
        ↓
Anomaly model
        ↓
Anomaly map
        ↓
Threshold
        ↓
Defect decision
```

Study false positives aggressively.

---

### 89. Deployable Industrial Anomaly Vision

AnomaVision demonstrates anomaly detection with deployment options including PyTorch, ONNX, TorchScript and OpenVINO. ([YouTube][40])

This is much closer to the direction you asked for:

> **model + deployment engineering**, not model alone.

---

### 90. Raspberry Pi + Hailo Custom Vision System

Train a custom detector, convert PyTorch → ONNX and deploy to Hailo/Raspberry Pi hardware. ([YouTube][41])

You now deal with:

* model conversion
* accelerator formats
* quantization
* limited hardware
* inference latency
* camera input

That is genuine edge-CV engineering.

---

# Phase 5 — Medical, Search, MLOps & Production Deployment

## Projects 91–100

These are the ones I would pay particular attention to as a software engineer.

---

## 91. Medical Imaging Platform with PyTorch + MONAI

Learn a real healthcare-oriented computer-vision stack using PyTorch and MONAI. ([YouTube][42])

Study:

* NIfTI
* volumes
* medical transforms
* 3D tensors
* medical datasets
* specialized metrics
* MONAI pipelines

---

## 92. Automatic Liver Segmentation

Implement medical organ segmentation using PyTorch/MONAI. ([YouTube][43])

Extend it into:

```text
CT Volume
 ↓
Preprocessing
 ↓
3D segmentation
 ↓
Liver mask
 ↓
Volume calculation
 ↓
Visualization
```

---

## 93. 3D Tumor Data Pipeline

Learn how to preprocess 3D NIfTI volumes for tumor/organ segmentation. ([YouTube][44])

This is valuable because production ML pain often lives in **data preprocessing**, not architectures.

---

## 94. MONAI Auto3DSeg System

Explore MONAI Auto3DSeg for automated 3D medical-image training. ([YouTube][45])

Compare automated configuration against your manually engineered medical segmentation pipeline.

---

## 95. Semantic Image Search Platform

Build a real image-search application using CLIP embeddings and Flask. ([YouTube][46])

Architecture:

```text
Images
 ↓
CLIP Encoder
 ↓
Embeddings
 ↓
Vector Index
      ↑
Text Query
 ↓
CLIP Text Encoder
 ↓
Nearest-Neighbour Search
 ↓
Results
```

For your version, replace simple similarity search with:

* FAISS/Qdrant
* PostgreSQL metadata
* FastAPI
* background indexing
* object storage

This is an excellent **CV + backend** project.

---

## 96. GPU-Aware PyTorch Inference API

This is one of the most relevant tutorials for production engineering.

It builds an asynchronous inference system using **PyTorch + FastAPI + Celery**, including GPU-aware processing. ([YouTube][47])

Architecture:

```text
Client
  ↓
FastAPI
  ↓
Queue
  ↓
Celery
  ↓
GPU Worker
  ↓
PyTorch Model
  ↓
Result Store
  ↓
Client
```

Study this carefully.

---

## 97. Production Computer Vision Platform with Docker Compose

A production-style CV platform tutorial combines preprocessing, CNN training, checkpoint resolution and Docker Compose deployment. ([YouTube][48])

I would use this project to practice actual repository architecture:

```text
computer-vision-platform/
│
├── api/
├── training/
├── inference/
├── datasets/
├── models/
├── workers/
├── tests/
├── docker/
├── configs/
│
├── docker-compose.yml
├── pyproject.toml
└── Makefile
```

---

## 98. Deep-Learning MLOps with MLflow + DVC

Build an end-to-end deep-learning project using:

* PyTorch
* MLflow
* DVC
* experiment tracking
* dataset/model versioning

The tutorial focuses on using MLflow and DVC through the ML lifecycle. ([YouTube][49])

This fills a major gap that ordinary CV tutorials ignore.

---

## 99. Full Object-Detection MLOps System

This is another especially relevant course because it combines object detection with **MLflow, DVC and CI/CD** rather than stopping after training. ([YouTube][50])

Your finished architecture should resemble:

```text
GitHub
  ↓
CI
  ↓
Tests
  ↓
Dataset Version
  ↓
Training Pipeline
  ↓
MLflow
  ↓
Model Registry
  ↓
Docker Image
  ↓
Deployment
```

---

# 100. High-Performance Vision Inference Platform

Do this as your final project.

You actually need several tutorials for this project.

### A. Export the model

Ultralytics' deployment tutorial covers export to formats including **ONNX, OpenVINO, TensorRT and CoreML**. ([YouTube][51])

### B. Optimize inference

A TensorRT tutorial specifically focuses on improving deep-learning inference performance. ([YouTube][52])

### C. Serve it

Deploy the object detector through **NVIDIA Triton Inference Server**. ([YouTube][53])

### D. Video production pipeline

A YOLO11/DeepStream tutorial covers PyTorch-to-ONNX conversion and optimized inference integration. ([YouTube][54])

Build:

```text
                   ┌─────────────┐
Camera / RTSP ───→ │  DeepStream │
                   └──────┬──────┘
                          ↓
                         GPU
                          ↓
                    TensorRT Model
                          ↓
                   ┌──────────────┐
                   │    Triton    │
                   │   Server     │
                   └──────┬───────┘
                          ↓
              Detection / Segmentation
                          ↓
                       Tracker
                          ↓
                   Business Logic
                          ↓
              Kafka / Redis / Queue
                          ↓
                       Backend
                          ↓
               PostgreSQL / Storage
                          ↓
                      Dashboard
```

This is the sort of project that moves beyond “I know PyTorch” toward:

> **I can engineer and operate a Computer Vision system.**

---

# Your full production course structure

You now have **projects 51–100**:

```text
PRODUCTION COMPUTER VISION
│
├── 51–60 Detection Engineering
│   ├── RF-DETR
│   ├── YOLO11
│   ├── RT-DETR
│   ├── DETR
│   ├── RTMDet
│   ├── Detectron2
│   ├── DINOv2
│   └── Data pipelines
│
├── 61–70 Segmentation Engineering
│   ├── YOLO segmentation
│   ├── SegFormer
│   ├── SAM
│   ├── SAM 2
│   ├── Grounding DINO
│   ├── Auto annotation
│   └── Geospatial CV
│
├── 71–80 Video Analytics
│   ├── Tennis
│   ├── Football
│   ├── Cricket
│   ├── Traffic
│   ├── Vehicles
│   ├── People counting
│   ├── ANPR
│   └── Retail
│
├── 81–90 Industrial / Tracking / Edge
│   ├── Safety monitoring
│   ├── Drowsiness
│   ├── DeepSORT
│   ├── ByteTrack/FairMOT
│   ├── Pose
│   ├── Industrial anomaly
│   └── Raspberry Pi/Hailo
│
└── 91–100 Production Infrastructure
    ├── MONAI
    ├── 3D Medical CV
    ├── CLIP Search
    ├── FastAPI
    ├── Celery
    ├── Docker
    ├── MLflow
    ├── DVC
    ├── CI/CD
    ├── ONNX
    ├── TensorRT
    ├── Triton
    └── DeepStream
```

## The production rule for every project

The YouTube tutorial should only be your **starting point**. For every one of these projects, force yourself to add the software-engineering layer:

```text
01. Proper Python package
02. requirements/pyproject
03. configuration files
04. Dataset versioning
05. Train/validation/test separation
06. Reproducible training
07. Experiment tracking
08. Saved checkpoints
09. Evaluation report
10. Error analysis
11. Unit tests
12. Integration tests
13. Logging
14. Docker
15. REST/gRPC inference
16. GPU support
17. Async/background jobs where appropriate
18. Database/storage
19. Monitoring
20. CI/CD
21. README
22. Architecture diagram
23. Benchmarks
24. Model card
25. Failure-case documentation
```

That distinction is crucial. **Watching 100 CV videos does not make you a CV engineer. Building 10–15 of these until they have tests, APIs, deployment, monitoring and documented failure modes does.**

For your software-engineering background, I would prioritize **51, 54, 55, 65, 71, 72, 76, 79, 88, 90, 95, 96, 97, 99 and 100**. Those 15 give you a far stronger production/research foundation than trying to complete all 50 superficially. ([YouTube][2])

[1]: https://github.com/facebookresearch/detectron2?utm_source=chatgpt.com "Detectron2 is a platform for object detection, segmentation ..."
[2]: https://www.youtube.com/watch?v=-OvpdLAElFA&utm_source=chatgpt.com "Roboflow's RF-DETR: How to Train SOTA for Object Detection ..."
[3]: https://www.youtube.com/watch?v=etjkjZoG2F0&utm_source=chatgpt.com "YOLOv11: How to Train for Object Detection on a Custom Dataset"
[4]: https://www.youtube.com/watch?v=sBARif4DnL4&utm_source=chatgpt.com "How to Train RT-DETR Object Detection Transformer on ..."
[5]: https://www.youtube.com/watch?v=AM8D4j9KoaU&utm_source=chatgpt.com "How to Train DETR Object Detection Transformer on Custom ..."
[6]: https://www.youtube.com/watch?v=5kgWyo6Sg4E&utm_source=chatgpt.com "How to Use MMDetection | Train RTMDet on a Custom Dataset"
[7]: https://www.youtube.com/watch?v=5dDN_uViEAU&utm_source=chatgpt.com "Train Object Detection Model with Detectron2 on Custom Data"
[8]: https://www.youtube.com/watch?v=APDU8p5O2yc&utm_source=chatgpt.com "DINOv2: How to Train for Object Detection on a Custom Dataset"
[9]: https://www.youtube.com/watch?v=fksJmIMIfXo&utm_source=chatgpt.com "YOLOv12 Object Detection Training Tutorial"
[10]: https://www.youtube.com/watch?v=qLO-MWzuRrs&utm_source=chatgpt.com "YOLOv9: Train Model on Custom Dataset | Object Detection"
[11]: https://www.youtube.com/watch?v=r0RspiLG260&utm_source=chatgpt.com "How to Train YOLO Object Detection Models in Google Colab ..."
[12]: https://www.youtube.com/watch?v=3LN23XJC28U&utm_source=chatgpt.com "YOLOv11 Instance Segmentation on Custom Dataset"
[13]: https://www.youtube.com/watch?v=4HNkBMfw-2o&utm_source=chatgpt.com "How To Train SegFormer on a Custom Dataset for Computer ..."
[14]: https://www.youtube.com/watch?v=83tnWs_YBRQ&utm_source=chatgpt.com "Fine-tune Segment Anything Model (SAM) using custom data"
[15]: https://www.youtube.com/watch?v=QnCGcFHZy9s&utm_source=chatgpt.com "SAM-2.1: How to Fine-Tune for Image Segmentation"
[16]: https://www.youtube.com/watch?v=oEQYStnF2l8&utm_source=chatgpt.com "Accelerate Image Annotation with SAM and Grounding DINO"
[17]: https://www.youtube.com/watch?v=A6m0mwUQUQU&utm_source=chatgpt.com "How to Auto Label Your Custom Dataset with Grounded SAM 2"
[18]: https://www.youtube.com/watch?v=bz2b0DgpCR0&utm_source=chatgpt.com "Person Segmentation Using YOLOv8 | Train Your Own Model ..."
[19]: https://www.youtube.com/watch?v=DMRlOWfRBKU&utm_source=chatgpt.com "YOLOv8 Instance Segmentation on Custom Dataset"
[20]: https://www.youtube.com/watch?v=Ac20oEYYdMM&utm_source=chatgpt.com "PyTorch/Python/R Geospatial Semantic Segmentation (DeepLabv3 ..."
[21]: https://www.youtube.com/watch?v=IvJpChd5Qi8&utm_source=chatgpt.com "PyTorch Segmentation Model U-Net"
[22]: https://www.youtube.com/watch?v=L23oIHZE14w&utm_source=chatgpt.com "Build an AI/ML Tennis Analysis system with YOLO, PyTorch ..."
[23]: https://www.youtube.com/watch?v=neBZ6huolkg&utm_source=chatgpt.com "Build an AI/ML Football Analysis system with YOLO, OpenCV ..."
[24]: https://www.youtube.com/watch?v=22kkSIxPC14&utm_source=chatgpt.com "Build a Football Analysis System Using YOLO11 and ..."
[25]: https://www.youtube.com/watch?v=QCG8QMhga9k&utm_source=chatgpt.com "Football Players Tracking | YOLOv5 + ByteTRACK | Google ..."
[26]: https://www.youtube.com/watch?v=BOoewzRyMfA&utm_source=chatgpt.com "Fine-Tune YOLOv8 Pose for Cricket Bowling Analysis ..."
[27]: https://www.youtube.com/watch?v=IiTJzwH8GRk&utm_source=chatgpt.com "AI Traffic Analysis: Real-Time Speed Tracking & Heatmaps ..."
[28]: https://www.youtube.com/watch?v=-6_8eora0rY&utm_source=chatgpt.com "22. Vehicle Detection and Counting | Computer Vision Project ..."
[29]: https://www.youtube.com/watch?v=JCkvJNaO7vQ&utm_source=chatgpt.com "People Counting System (Shopping Mall) | yolov8 object ..."
[30]: https://www.youtube.com/watch?v=fyJB1t0o0ms&utm_source=chatgpt.com "Automatic number plate recognition with Python, Yolov8 and ..."
[31]: https://www.youtube.com/watch?v=rlRPx8Sr914&utm_source=chatgpt.com "Training a Retail Product Detection Mode l Using YOLO NAS"
[32]: https://www.youtube.com/watch?v=cZuvAbN6UBU&utm_source=chatgpt.com "End to End Helmet Detection Project Implementation Using ..."
[33]: https://www.youtube.com/watch?v=tFNJGim3FXw&utm_source=chatgpt.com "Deep Drowsiness Detection using YOLO, Pytorch and Python"
[34]: https://www.youtube.com/watch?v=GkZRKaQZ_ys&utm_source=chatgpt.com "Deep SORT & Torchvision: Mastering Object Tracking for Real ..."
[35]: https://www.youtube.com/watch?v=-O19-7CYNko&utm_source=chatgpt.com "YOLO11/YOLO10 and DeepSORT: Object Detection and ..."
[36]: https://www.youtube.com/watch?v=UDj9hbwuHBU&utm_source=chatgpt.com "Object Tracking and Reidentification with FairMOT"
[37]: https://www.youtube.com/watch?v=xX9fPmclEHY&utm_source=chatgpt.com "Keypoints Detection on Custom Dataset Using Detectron2 ..."
[38]: https://www.youtube.com/watch?v=gA5N54IO1ko&utm_source=chatgpt.com "Train pose detection Yolov8 on custom data | Keypoint ..."
[39]: https://www.youtube.com/watch?v=lOFv59Hvr50&utm_source=chatgpt.com "#1 Anomaly Detection Computer Vision: Pytorch Project"
[40]: https://www.youtube.com/watch?v=F80gLvU0DK0&utm_source=chatgpt.com "Build World Anomaly Detection in 30 Seconds! AnomaVision ..."
[41]: https://www.youtube.com/watch?v=7pgSFgqo8gY&utm_source=chatgpt.com "Raspberry Pi AI Kit - Custom YOLOV8 Object Detection ..."
[42]: https://www.youtube.com/watch?v=M3ZWfamWrBM&utm_source=chatgpt.com "PyTorch and Monai for AI Healthcare Imaging - YouTube"
[43]: https://www.youtube.com/watch?v=AU4KlXKKnac&utm_source=chatgpt.com "Automatic Liver Segmentation Using PyTorch and Monai - YouTube"
[44]: https://www.youtube.com/watch?v=83FLt4fPNGs&utm_source=chatgpt.com "Preprocessing 3D Volumes for Tumor Segmentation using PyTorch ..."
[45]: https://www.youtube.com/watch?v=wEfLVnL-7D4&utm_source=chatgpt.com "MONAI SSL and Auto3DSeg - YouTube"
[46]: https://www.youtube.com/watch?v=38LsOFesigg&utm_source=chatgpt.com "Build a Smart Image Search App with OpenAI CLIP + Flask ..."
[47]: https://www.youtube.com/watch?v=H-8WVvhj4UM&utm_source=chatgpt.com "Deploy Deep Learning Models with FastAPI & Celery"
[48]: https://www.youtube.com/watch?v=KRKHSDJ4EwU&utm_source=chatgpt.com "Lesson 23–24: Build a Full Computer Vision Platform ..."
[49]: https://www.youtube.com/watch?v=-NOIWzjJK-4&utm_source=chatgpt.com "End to end Deep Learning Project Implementation using ..."
[50]: https://www.youtube.com/watch?v=kuW52P8cpQ8&utm_source=chatgpt.com "End to End Object Detection Project | Full Course | iNeuron"
[51]: https://www.youtube.com/watch?v=K69DUpSBNdA&utm_source=chatgpt.com "How to Export the Ultralytics YOLO11 to ONNX, OpenVINO and ..."
[52]: https://www.youtube.com/watch?v=cWFOKWIDFJ4&utm_source=chatgpt.com "Boost Deep Learning Inference Performance with TensorRT ..."
[53]: https://www.youtube.com/watch?v=SQ4UPuqOaVE&utm_source=chatgpt.com "Deploying an Object Detection Model with Nvidia Triton ..."
[54]: https://www.youtube.com/watch?v=hvGqrVT2wPg&utm_source=chatgpt.com "How to use Ultralytics YOLO11 models with NVIDIA ..."
