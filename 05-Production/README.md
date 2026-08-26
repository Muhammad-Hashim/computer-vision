
# Production Computer Vision — 25 Projects

## Phase 1 — Detection Engineering

### Projects 1–5

| #      | Project                             | Stack / Main Learning                                               | YouTube                                                                    |
| ------ | ----------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| **01** | RF-DETR Production Detector         | Transformer detection, custom dataset, evaluation, deployment       | [RF-DETR Custom Training](https://www.youtube.com/watch?v=-OvpdLAElFA)     |
| **02** | DETR Research Implementation        | PyTorch Lightning, COCO, custom DataLoader, research-style training | [DETR on Custom Dataset](https://www.youtube.com/watch?v=AM8D4j9KoaU)      |
| **03** | RTMDet + MMDetection                | Config-driven experiments, OpenMMLab, reproducibility               | [RTMDet with MMDetection](https://www.youtube.com/watch?v=5kgWyo6Sg4E)     |
| **04** | Detectron2 Detection System         | Dataset registration, training, evaluation, framework internals     | [Detectron2 Custom Detection](https://www.youtube.com/watch?v=5dDN_uViEAU) |
| **05** | Dataset-to-Model Detection Pipeline | Label Studio → dataset → training → evaluation → inference          | [Dataset-to-YOLO Pipeline](https://www.youtube.com/watch?v=r0RspiLG260)    |

### Why remove the others?

Your original detection phase separately has:

```text
RF-DETR
YOLO11
RT-DETR
DETR
RTMDet
Detectron2
DINOv2
YOLOv12
YOLOv9
Dataset pipeline
```



You do **not** need three YOLO generations as three projects.

Learning:

```text
YOLO9
YOLO11
YOLO12
```

is much less valuable than learning:

```text
Ultralytics
vs
Detectron2
vs
MMDetection
vs
Transformer detector
```

because those expose you to different engineering ecosystems.

---

# Phase 2 — Segmentation & Foundation Models

### Projects 6–10

| #      | Project                            | Main Learning                                                     | YouTube                                                                         |
| ------ | ---------------------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| **06** | SegFormer Production Segmentation  | Transformer segmentation, Lightning, IoU/Dice/latency comparison  | [SegFormer Custom Training](https://www.youtube.com/watch?v=4HNkBMfw-2o)        |
| **07** | Fine-Tune SAM                      | Domain-specific foundation-model adaptation                       | [Fine-Tune SAM](https://www.youtube.com/watch?v=83tnWs_YBRQ)                    |
| **08** | Grounding DINO + SAM Auto-Labeling | Automatic annotation + human verification                         | [SAM + Grounding DINO](https://www.youtube.com/watch?v=oEQYStnF2l8)             |
| **09** | Geospatial Building Segmentation   | Tiling, giant images, patch inference, stitching                  | [Geospatial Semantic Segmentation](https://www.youtube.com/watch?v=Ac20oEYYdMM) |
| **10** | Production PyTorch U-Net           | Proper segmentation repository, losses, metrics, tests, inference | [Production-Structured U-Net](https://www.youtube.com/watch?v=IvJpChd5Qi8)      |

The auto-labeling project is one of the most useful projects in your source because it introduces an actual **data-engineering loop**, not just another architecture. 

```text
Raw images
    ↓
Grounding DINO
    ↓
Candidate boxes
    ↓
SAM
    ↓
Masks
    ↓
Human review
    ↓
Corrected annotations
    ↓
Training dataset
```

I would therefore merge SAM 2 / Grounded SAM 2 experimentation into **Project 7–8**, rather than making each model release its own repository.

---

# Phase 3 — Video Analytics

### Projects 11–15

| #      | Project                         | Main Learning                                                    | YouTube                                                                 |
| ------ | ------------------------------- | ---------------------------------------------------------------- | ----------------------------------------------------------------------- |
| **11** | Tennis Analytics Platform       | Detection + tracking + court keypoints + geometry + analytics    | [Full Tennis Analysis](https://www.youtube.com/watch?v=L23oIHZE14w)     |
| **12** | Football Analytics Service      | Detection, tracking, teams, camera motion, GPU jobs              | [Full Football Analysis](https://www.youtube.com/watch?v=neBZ6huolkg)   |
| **13** | Intelligent Traffic Analytics   | RTSP, detection, tracking, perspective calibration, speed, lanes | [Traffic Speed + Heatmaps](https://www.youtube.com/watch?v=IiTJzwH8GRk) |
| **14** | Pakistan ANPR System            | Plate detection, preprocessing, OCR, temporal voting, DB         | [ANPR YOLO + OCR](https://www.youtube.com/watch?v=fyJB1t0o0ms)          |
| **15** | Retail People & Shelf Analytics | People counting + occupancy + product detection + stock alerts   | [Retail Product Detection](https://www.youtube.com/watch?v=rlRPx8Sr914) |

Your original list uses multiple projects for football detection, ByteTrack, newer YOLO football, traffic counting, etc.  

Merge them.

For example, Project 12 should evolve into:

```text
Upload match
    ↓
FastAPI
    ↓
Job Queue
    ↓
GPU Worker
    ↓
Player/Ball Detection
    ↓
Tracking
    ↓
Team Classification
    ↓
Camera Motion
    ↓
Pitch Transformation
    ↓
Analytics
    ↓
JSON + Processed Video
```

That's production work.

---

# Phase 4 — Tracking, Pose, Industrial & Edge

### Projects 16–20

| #      | Project                               | Main Learning                                                       | YouTube                                                                    |
| ------ | ------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| **16** | Industrial Safety Monitoring          | PPE + zones + rule engine + event generation                        | [Helmet Detection Project](https://www.youtube.com/watch?v=cZuvAbN6UBU)    |
| **17** | Multi-Object Tracking Research        | DeepSORT vs ByteTrack vs BoT-SORT, Re-ID, association               | [DeepSORT + TorchVision](https://www.youtube.com/watch?v=GkZRKaQZ_ys)      |
| **18** | Custom Pose Analytics                 | Keypoint annotations, pose training, geometry, posture analytics    | [Custom YOLO Pose](https://www.youtube.com/watch?v=gA5N54IO1ko)            |
| **19** | Industrial Anomaly Detection Platform | Feature learning, anomaly maps, localization, deployment comparison | [PyTorch Anomaly Detection](https://www.youtube.com/watch?v=lOFv59Hvr50)   |
| **20** | Edge Vision on Raspberry Pi/Hailo     | PyTorch → ONNX → accelerator, quantization, latency                 | [Raspberry Pi + Hailo Vision](https://www.youtube.com/watch?v=7pgSFgqo8gY) |

Your original #88 and #89 are essentially two stages of the same industrial-anomaly journey: first learn the anomaly model, then deployment formats such as ONNX/TorchScript/OpenVINO. 

Make them **one repository**:

```text
Industrial-Anomaly/
│
├── training/
├── evaluation/
├── anomaly_localization/
├── export/
│   ├── onnx/
│   ├── torchscript/
│   └── openvino/
├── serving/
└── benchmarks/
```

Much stronger.

---

# Phase 5 — Medical & Search Engineering

### Projects 21–22

| #      | Project                        | Main Learning                                                | YouTube                                                          |
| ------ | ------------------------------ | ------------------------------------------------------------ | ---------------------------------------------------------------- |
| **21** | 3D Medical Imaging Platform    | MONAI, NIfTI, 3D transforms, segmentation, volume processing | [PyTorch + MONAI](https://www.youtube.com/watch?v=M3ZWfamWrBM)   |
| **22** | Semantic Image Search Platform | CLIP, FAISS/Qdrant, metadata, FastAPI, background indexing   | [CLIP Image Search](https://www.youtube.com/watch?v=38LsOFesigg) |

I would merge the original:

```text
91 MONAI
92 Liver Segmentation
93 3D Tumor Pipeline
94 Auto3DSeg
```

into **one serious medical-imaging project**.

Those topics belong together.

Your original medical section already shows how closely related they are: volumes, 3D tensors, NIfTI preprocessing and segmentation. 

---

# Phase 6 — Production Infrastructure

These are the projects you should take especially seriously.

### Projects 23–25

| #      | Project                                    | Main Learning                                               | YouTube                                                                       |
| ------ | ------------------------------------------ | ----------------------------------------------------------- | ----------------------------------------------------------------------------- |
| **23** | GPU-Aware Async Inference Platform         | FastAPI, Celery, queues, GPU workers, result store          | [FastAPI + Celery Deep Learning](https://www.youtube.com/watch?v=H-8WVvhj4UM) |
| **24** | Full CV MLOps Platform                     | PyTorch, DVC, MLflow, CI/CD, model registry, Docker         | [MLflow + DVC End-to-End](https://www.youtube.com/watch?v=-NOIWzjJK-4)        |
| **25** | High-Performance Vision Inference Platform | ONNX, TensorRT, Triton, DeepStream, streaming, benchmarking | Multiple videos below                                                         |

Your source correctly identifies these infrastructure projects as especially relevant for moving from model development into actual production engineering.  

---

# Project 25 — High-Performance CV Platform

Don't try to learn this from one video.

### A. Model Export

[YOLO → ONNX / OpenVINO / TensorRT](https://www.youtube.com/watch?v=K69DUpSBNdA)

### B. TensorRT Optimization

[TensorRT Performance Optimization](https://www.youtube.com/watch?v=cWFOKWIDFJ4)

### C. Triton Serving

[NVIDIA Triton Object Detection](https://www.youtube.com/watch?v=SQ4UPuqOaVE)

### D. DeepStream

[YOLO11 + DeepStream](https://www.youtube.com/watch?v=hvGqrVT2wPg)

Build:

```text
RTSP / Camera / API
          ↓
      DeepStream
          ↓
     preprocessing
          ↓
        GPU
          ↓
TensorRT optimized model
          ↓
       Triton
          ↓
Detection / Segmentation / Pose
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

That follows the architecture proposed for the final project in your source. 

# Final Production 25

```text
PRODUCTION COMPUTER VISION

LEVEL 1 — DETECTION ENGINEERING

01  RF-DETR Production Detector
02  DETR Research Implementation
03  RTMDet + MMDetection
04  Detectron2 Detection System
05  Dataset-to-Model Pipeline

                 ↓

LEVEL 2 — SEGMENTATION / FOUNDATION MODELS

06  SegFormer Production Segmentation
07  Fine-Tuned SAM
08  Grounding DINO + SAM Auto-Labeling
09  Geospatial Segmentation
10  Production PyTorch U-Net

                 ↓

LEVEL 3 — VIDEO ANALYTICS

11  Tennis Analytics
12  Football Analytics Service
13  Traffic Analytics
14  Pakistan ANPR
15  Retail Analytics

                 ↓

LEVEL 4 — INDUSTRIAL / TRACKING / EDGE

16  Industrial Safety Monitoring
17  Multi-Object Tracking Research
18  Custom Pose Analytics
19  Industrial Anomaly Detection
20  Raspberry Pi/Hailo Edge Vision

                 ↓

LEVEL 5 — SPECIALIZED ENGINEERING

21  3D Medical Imaging Platform
22  Semantic Image Search

                 ↓

LEVEL 6 — PRODUCTION INFRASTRUCTURE

23  GPU Async Inference Platform
24  Full CV MLOps Platform
25  High-Performance GPU Vision Platform
```


