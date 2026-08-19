## First: the rule for all 30 projects

Every project must pass these **4 gates**.

### Gate 1 — Data engineering

You do not simply download a Kaggle ZIP and start training.

Do:

```text
Problem definition
↓
Define classes / annotation policy
↓
Collect public + your own data
↓
Remove duplicates/corrupt samples
↓
Label some data yourself
↓
Annotation QA
↓
Create train / validation / test sets
↓
Version dataset
```

Label types will change with the problem:

```text
Classification → image-level class
Detection      → bounding boxes
Segmentation   → masks/polygons
Pose           → keypoints
Tracking       → boxes + object IDs
Action         → video/clip labels
OCR            → region + transcription
Geospatial     → masks/polygons/change labels
```

Label Studio currently provides interfaces for classification, bounding boxes, segmentation, keypoints, OCR, video and other CV annotation tasks, so one annotation tool can cover much of this roadmap. ([Label Studio][1])

### Gate 2 — ML experimentation

Your real ML loop should be:

```text
baseline
↓
train
↓
validation
↓
metrics
↓
inspect failures
↓
identify failure category
↓
fix data/model/augmentation
↓
experiment again
↓
final test set ONCE
```

PyTorch's current training material explicitly separates datasets/data loading, modeling, optimization and model saving into a complete ML workflow. ([PyTorch Documentation][2])

Use MLflow from early projects rather than keeping results in filenames such as `best-final-v2-really-final.pt`. MLflow can record parameters, metrics, artifacts, dataset metadata and model versions. ([MLflow AI Platform][3])

### Gate 3 — ML engineering

Your repository should evolve from the structure you already had in the previous roadmap: separate datasets, models, training, evaluation, inference, tests and deployment instead of one giant notebook. 

Use roughly:

```text
project/
├── configs/
├── data/
│   ├── raw/
│   ├── annotations/
│   ├── processed/
│   └── splits/
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── inference/
│   └── utils/
├── tests/
├── scripts/
├── train.py
├── evaluate.py
├── predict.py
├── Dockerfile
├── pyproject.toml
└── README.md
```

Version large data/model artifacts instead of silently replacing them. DVC is designed around applying version-control practices to ML data and artifacts. ([DVC][4])

### Gate 4 — Product engineering

For the stronger projects:

```text
trained model
↓
export
↓
ONNX
↓
inference service
↓
FastAPI
↓
Docker
↓
frontend/dashboard
↓
database/object storage
↓
logs + latency metrics
↓
prediction feedback
↓
new labeled data
↓
retraining
```

ONNX Runtime supports exported PyTorch models for cross-platform inference. For larger GPU-serving systems, Triton adds HTTP/gRPC serving, batching, model management, health endpoints and inference metrics. ([ONNX Runtime][5]) FastAPI's official deployment documentation covers containerized API deployment with Docker. ([FastAPI][6])

---

# Your 30 projects

## Phase 1 — Learn the complete ML lifecycle

### Projects 1–6

Do not waste this phase on MNIST ten different ways.

### 1. Waste Sorting AI

**Problem:** classify recyclable waste.

**Data/labeling:** plastic, glass, cardboard, metal, paper, organic, unknown. Start with public data, then photograph and manually label your own samples.

**ML:** CNN baseline → transfer learning ResNet/EfficientNet → augmentations → class-imbalance analysis.

**Metrics:** macro F1, per-class precision/recall, confusion matrix.

**Product:** web page where a user uploads a photo and receives category + confidence.

**You learn:** complete classification lifecycle.

---

### 2. Plant Disease Diagnosis

**Problem:** image → plant disease class.

**Data:** combine a public plant dataset with real outdoor photos.

**Important challenge:** backgrounds, lighting and camera differences.

**ML loop:** baseline → transfer learning → augmentation → failure analysis by plant/disease.

**Product:** mobile-friendly image-upload application.

**You learn:** domain shift.

---

### 3. Industrial Defect Classification

Example:

```text
normal
scratch
dent
contamination
crack
```

Collect or use industrial surface imagery.

Manually review difficult examples.

**Product:** quality-control dashboard.

**You learn:** false negatives matter differently from false positives.

This becomes preparation for one of your flagship systems.

---

### 4. Food Recognition System

Instead of merely:

```text
image → pizza
```

build:

```text
image
↓
food category
↓
top-3 predictions
↓
confidence
↓
unknown/reject mechanism
```

**You learn:** confidence calibration and open-world behavior.

---

### 5. Traffic Sign Recognition

Use classification first.

Then deliberately test:

* darkness
* blur
* rotation
* occlusion
* tiny signs
* unusual camera angles

**Product:** webcam/video inference.

**You learn:** robustness testing.

---

### 6. Visual Similarity Search

This is your transition away from plain classifiers.

```text
product image
↓
embedding
↓
vector search
↓
similar products
```

Use a pretrained vision encoder such as CLIP.

**Product:** upload a shoe/chair/product image → retrieve visually similar items.

**You learn:** embeddings, nearest-neighbor retrieval and ranking.

---

# Phase 2 — Detection + real video systems

### Projects 7–15

Ultralytics currently exposes detection, segmentation, pose and tracking workflows, making this phase suitable for learning a consistent modern CV toolchain. ([Ultralytics Docs][7])

### 7. Custom Object Detector From Your Own Dataset

This is mandatory.

Choose 4–8 physical objects yourself.

Example:

```text
bottle
cup
keyboard
mouse
phone
headphones
```

Collect images yourself.

Annotate **bounding boxes yourself**.

Then:

```text
annotation v1
↓
train
↓
inspect bad detections
↓
collect hard examples
↓
annotation v2
↓
retrain
```

**You learn:** the real detection data loop.

---

### 8. PPE Safety Detection

Detect:

```text
person
helmet
vest
boots
```

Then implement business rules:

```text
person + no helmet → violation
person + no vest   → violation
```

Not merely detection.

**Product:** safety-monitoring dashboard with violations and timestamps.

---

### 9. Fire + Smoke Detection

Train a custom detector.

Spend serious effort collecting:

```text
fire
smoke
fog
cloud
sunlight
steam
red objects
```

Negative samples matter enormously here.

**Product:** RTSP/video monitoring + alert event generation.

**You learn:** false-positive reduction.

---

### 10. Pothole Detection System

Collect road imagery.

Annotate bounding boxes.

Test across:

* daytime
* rain
* shadows
* different roads
* small potholes

**Product:** upload road survey/video → detected potholes + severity list.

---

### 11. Retail Shelf Product Detector

Detect products on store shelves.

Difficulty:

```text
many objects
small objects
occlusion
similar packaging
dense scenes
```

**Product:** inventory count and missing-stock dashboard.

---

### 12. Industrial Defect Detector

Move Project 3 from:

```text
whole image → defect
```

to:

```text
image → exact defect location
```

Classes could include:

```text
crack
scratch
dent
contamination
missing-part
```

Label Studio specifically supports bounding-box annotation workflows for quality-control defects. ([Label Studio][8])

---

### 13. Vehicle Detection + Tracking

Pipeline:

```text
video
↓
vehicle detection
↓
ByteTrack / BoT-SORT
↓
persistent vehicle ID
↓
trajectory
```

Ultralytics' current tracking workflow supports both ByteTrack and BoT-SORT. ([Ultralytics Docs][9])

**You learn:** temporal CV.

---

### 14. Traffic Counter + Analytics

Extend #13.

Now create:

```text
car count
truck count
motorbike count
direction
lane
entry/exit
time-of-day statistics
```

**Product:** real dashboard, not just OpenCV text painted over a video.

---

### 15. Vehicle Speed Estimation

Pipeline:

```text
detection
↓
tracking
↓
camera calibration
↓
movement
↓
pixel → world coordinates
↓
speed estimate
```

This teaches you that a CV product often contains **geometry and domain logic around the neural network**.

---

# Phase 3 — Segmentation, pose, temporal vision, OCR

### Projects 16–23

### 16. Road/Lane Segmentation

Manually annotate masks/polygons for some of your dataset.

Train:

```text
baseline U-Net
vs
pretrained segmentation model
```

Metrics:

```text
IoU
Dice
precision
recall
```

**Product:** road-scene segmentation API.

---

### 17. Crack Segmentation

Instead of bounding boxes:

```text
exact crack pixels
```

Thin objects make this substantially harder.

**You learn:** masks, class imbalance and boundary quality.

---

### 18. Building Segmentation From Satellite Images

Input:

```text
satellite/aerial image
```

Output:

```text
building masks
```

Then:

```text
mask
↓
polygonization
↓
GeoJSON
↓
map
```

Now you are combining CV + GIS rather than stopping at a notebook.

---

### 19. Flood/Water Segmentation

Use satellite imagery from different dates.

Train water segmentation.

Then calculate:

```text
area before
area after
new flooded region
estimated affected area
```

**Product:** map-based monitoring application.

---

### 20. Exercise Form Coach

Use pose estimation.

Keypoints are the natural annotation/output structure for pose problems. ([Ultralytics Docs][10])

Start:

```text
person
↓
body keypoints
↓
joint angles
↓
exercise state
↓
rep counter
```

Then add:

```text
incorrect posture
partial repetition
too shallow
```

**Product:** browser/webcam exercise coach.

---

### 21. Fall Detection

Don't solve this as one-frame classification.

Use:

```text
video
↓
pose/keypoints
↓
temporal sequence
↓
fall probability
```

Create hard negatives:

```text
sitting
lying intentionally
bending
tying shoes
picking object up
```

**You learn:** temporal false-positive analysis.

---

### 22. Sign-Language Action Recognition

Pipeline:

```text
video
↓
hand/body keypoints or frame features
↓
sequence
↓
LSTM / Transformer
↓
gesture/action
```

This replaces several redundant pose-counter projects from the original 100-project plan.

---

### 23. Pakistan Number Plate Recognition

This should be much more than EasyOCR.

```text
camera
↓
vehicle detector
↓
plate detector
↓
perspective correction
↓
OCR
↓
format validation
↓
confidence filtering
↓
database
```

Label:

```text
vehicle boxes
plate boxes
plate transcription
```

This project becomes one of your **three flagships**.

---

# Phase 4 — Advanced product systems

### Projects 24–30

These seven should feel like small companies could actually use them.

### 24. Invoice/Receipt Understanding

Pipeline:

```text
PDF/image
↓
document preprocessing
↓
text detection
↓
OCR
↓
layout understanding
↓
field extraction
↓
structured JSON
```

Extract:

```json
{
  "invoice_number": "...",
  "vendor": "...",
  "date": "...",
  "subtotal": 0,
  "tax": 0,
  "total": 0,
  "items": []
}
```

Label Studio's document interfaces support regions, transcription, tables and document classifications. ([Label Studio][11])

**Product:** upload invoices → downloadable structured data.

---

### 25. ID/Document Reader

Detect:

```text
document
photo
name
ID number
date fields
```

Then OCR.

Add:

```text
perspective correction
blur detection
glare detection
cropping quality
```

**You learn:** preprocessing pipelines.

Do not turn this into an identity-surveillance product; keep it document-processing focused.

---

### 26. Sports Analytics

Choose football.

Pipeline:

```text
video
↓
player detection
↓
ball detection
↓
tracking
↓
team classification
↓
field calibration
↓
trajectories
↓
statistics
```

Outputs:

```text
possession
heatmaps
player movement
distance travelled
passes
```

This is a serious CV engineering project.

---

### 27. Industrial Visual Anomaly Detection

Now assume you don't have labels for every possible defect.

Learn:

```text
normal examples
↓
feature learning
↓
anomaly score
↓
anomaly localization
```

Compare it with your supervised defect detector.

**You learn:** anomaly detection versus supervised detection.

---

### 28. Semantic Image Search Platform

Take #6 to product level.

Architecture:

```text
image upload
↓
CLIP embedding
↓
vector DB
↓
nearest-neighbour search
↓
rank
↓
results
```

Support both:

```text
image → similar images
text  → images
```

Example:

> "modern red chair with wooden legs"

**Product:** searchable private image library.

---

### 29. Satellite Change Detection Platform

Input:

```text
Location
+
Image at T1
+
Image at T2
```

Output:

```text
new buildings
removed buildings
road changes
water changes
vegetation changes
```

Pipeline:

```text
imagery
↓
alignment
↓
tiling
↓
model
↓
change mask
↓
vectorization
↓
GeoJSON
↓
interactive map
```

This becomes flagship #3.

---

### 30. Multi-Camera Vision AI Platform

Your final project integrates what the previous 29 taught you.

A user should be able to:

```text
create workspace
↓
connect/upload camera
↓
select model
↓
configure zones
↓
run inference
↓
view detections
↓
search events
↓
review false predictions
↓
correct annotation
↓
send corrections to training dataset
```

Support at least:

```text
person detection
vehicle detection
tracking
line crossing
zone occupancy
alerts
```

This is your **capstone**, not another model-training exercise.

---

# How you should split datasets

Do **not** automatically randomly split every dataset.

A good starting point is:

```text
Training     70%
Validation   15%
Test         15%
```

but **what you separate matters more than the exact percentages**.

### Classification

Use stratification where appropriate:

```text
70 / 15 / 15
```

Keep class distribution reasonably represented across splits.

Scikit-learn provides stratified random splitting directly through its model-selection utilities. ([Scikit-learn][12])

### Detection / segmentation

Split by **source**, not merely image.

For example:

```text
camera A → training
camera B → validation
camera C → test
```

when you want to know whether the system generalizes to new cameras.

### Video

Never do this:

```text
video.mp4

frame001 → train
frame002 → test
frame003 → train
frame004 → val
```

Those frames are nearly the same scene.

Instead:

```text
video 1-7 → train
video 8   → val
video 9-10 → test
```

Group-based splitting exists specifically to keep related samples together rather than scattering the same group across train/test partitions. ([Scikit-learn][13])

### OCR

Split by:

```text
document
template
company/customer
```

rather than random crops from the same document.

### Satellite

Split geographically:

```text
Region A/B/C → train
Region D     → validation
Region E     → test
```

For change detection, also consider temporal separation.

That gives you a much more honest test.

---

# Your proper ML loop

For **every one of these 30**, keep this loop:

```text
              ┌──────────────┐
              │ Collect Data │
              └──────┬───────┘
                     ↓
              ┌──────────────┐
              │ Label / QA   │
              └──────┬───────┘
                     ↓
              ┌──────────────┐
              │ Version Data │
              └──────┬───────┘
                     ↓
              ┌──────────────┐
              │ Train Model  │
              └──────┬───────┘
                     ↓
              ┌──────────────┐
              │ Validate     │
              └──────┬───────┘
                     ↓
              ┌──────────────┐
              │ Error Analyse│
              └──────┬───────┘
                     ↓
            Bad cases?
               ↙         ↘
             YES          NO
              ↓            ↓
       Collect/label      Test
       more examples       ↓
              │        Register model
              └──────→     ↓
                         Deploy
                           ↓
                        Monitor
                           ↓
                     Collect failures
                           ↓
                        Retrain
```

MLflow is appropriate for the experiment/model portion of this loop because it records runs, parameters, metrics and artifacts and provides a model registry for lifecycle/version management. ([MLflow AI Platform][3])

Also save random seeds/configuration. PyTorch notes that perfect reproducibility across platforms/releases isn't guaranteed, but controlling randomness and deterministic behavior improves repeatability during development and debugging. ([PyTorch Documentation][14])

---

# The 3 projects I want you to take completely to production

Do **all 30** as serious ML repositories.

But don't try to build thirty SaaS products. That would turn learning into infrastructure maintenance.

Take only these **three** completely through production.

## #1 — Industrial Visual Inspection Platform

Combine:

```text
Project 3
+
Project 12
+
Project 17
+
Project 27
```

Final product:

```text
Camera/image
↓
quality inspection
↓
defect detection
↓
defect segmentation
↓
anomaly detection
↓
PASS / FAIL
↓
inspection history
↓
dashboard
```

Build:

* authentication
* dataset management
* annotation
* model training
* MLflow
* model registry
* FastAPI
* ONNX
* Docker
* PostgreSQL
* object storage
* dashboard
* prediction logs
* latency monitoring
* false-prediction review
* feedback dataset
* retraining pipeline

**This is probably your strongest general CV-engineer portfolio project.**

---

# #2 — Pakistan ANPR + Traffic Analytics Platform

Combine:

```text
Project 13
+
Project 14
+
Project 15
+
Project 23
```

Architecture:

```text
RTSP camera
      ↓
vehicle detector
      ↓
tracker
      ├────────────→ counting
      ├────────────→ speed
      └────────────→ plate detector
                         ↓
                       OCR
                         ↓
                    validation
                         ↓
                     database
```

Dashboard:

```text
Live cameras
Vehicles today
Vehicle types
Traffic/hour
Detected plates
Search by plate
Events
Confidence
Snapshots
```

This teaches **detection + tracking + OCR + streaming + backend engineering** in one system.

---

# #3 — Satellite Change Intelligence Platform

Combine:

```text
Project 18
+
Project 19
+
Project 29
```

Architecture:

```text
Satellite imagery T1/T2
↓
geospatial preprocessing
↓
tile generation
↓
segmentation/change model
↓
postprocessing
↓
polygon/vector generation
↓
GeoJSON
↓
PostGIS
↓
map frontend
```

Product:

```text
Choose area
Choose dates
        ↓
"Analyse"
        ↓
Map highlights changes

+42 buildings
-3 buildings
+1.8 km road
12.4 hectares flooded
```

This demonstrates considerably more engineering depth than another generic YOLO demo.

---

# How far to take the other 27

This distinction matters.

### Projects 1–6

```text
Data
✓

Training
✓

Evaluation
✓

MLflow
✓

Docker API
optional

Public deployment
not necessary
```

### Projects 7–15

```text
Custom labels
✓

Proper splits
✓

Experiment tracking
✓

Inference pipeline
✓

Docker
✓

Small demo UI
✓

24/7 production hosting
not necessary
```

### Projects 16–23

```text
Data pipeline
✓

Labeling
✓

Baseline comparison
✓

Error analysis
✓

API
✓

Demo
✓
```

### Projects 24–30

These should become much closer to real software:

```text
backend
frontend
database
model service
Docker
CI/CD
tests
monitoring
model versioning
data versioning
documentation
```

And **Projects #12/#27 combined, #23, and #29** are the three I'd turn into polished, publicly demonstrable production systems.

---

# Your actual roadmap

Forget:

```text
100 projects
```

Do:

```text
30 serious projects
│
├── 6   Core ML/CV
├── 9   Detection + tracking
├── 8   Segmentation/pose/OCR/video
└── 7   Advanced/product CV
```

And within them:

```text
30
│
├── every project:
│   data + labels + splits + training + evaluation
│
├── ~15:
│   proper inference application
│
├── ~7:
│   Docker/API/demo
│
└── 3:
    FULL PRODUCTION
    ↓
    Industrial Inspection
    ANPR + Traffic
    Satellite Change Intelligence
```

That portfolio is far more valuable than 100 tutorial repositories. It forces you to practice the part of computer vision that tutorials often hide: **dataset design → annotation → leakage-safe splitting → experimentation → error analysis → inference engineering → deployment → monitoring → feedback → retraining.**

[1]: https://labelstud.io/templates/gallery_interfaces?utm_source=chatgpt.com "Label Studio — Gallery of Interfaces templates"
[2]: https://docs.pytorch.org/tutorials/beginner/basics/intro?utm_source=chatgpt.com "Learn the Basics — PyTorch Tutorials 2.12.0+cu130 documentation"
[3]: https://mlflow.org/docs/latest/ml/tracking/?utm_source=chatgpt.com "ML Experiment Tracking | MLflow AI Platform"
[4]: https://www.dvc.org/?utm_source=chatgpt.com "Home – DVC"
[5]: https://onnxruntime.ai/docs/get-started/with-python.html?utm_source=chatgpt.com "Python | onnxruntime"
[6]: https://fastapi.tiangolo.com/deployment/docker/?utm_source=chatgpt.com "FastAPI in Containers - Docker - FastAPI"
[7]: https://docs.ultralytics.com/usage/cli?utm_source=chatgpt.com "Command Line Interface | Ultralytics"
[8]: https://labelstud.io/templates/use-cases/bbox_quality.html?utm_source=chatgpt.com "Object Detection with Bounding Boxes for Quality Control — Data Labeling"
[9]: https://docs.ultralytics.com/modes/track?utm_source=chatgpt.com "YOLO Multi-Object Tracking in Video | Ultralytics"
[10]: https://docs.ultralytics.com/tasks/pose?utm_source=chatgpt.com "Pose Estimation with YOLO | Ultralytics"
[11]: https://labelstud.io/templates/interfaces-document-ai?utm_source=chatgpt.com "Label Studio — Template for document AI labeling interfaces"
[12]: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html?highlight=model_selection+train_test_split&utm_source=chatgpt.com "train_test_split — scikit-learn 1.9.0 documentation"
[13]: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html?utm_source=chatgpt.com "GroupShuffleSplit — scikit-learn 1.9.0 documentation"
[14]: https://docs.pytorch.org/docs/stable/notes/randomness.html?highlight=reproducibility&utm_source=chatgpt.com "Reproducibility — PyTorch 2.13 documentation"
