

# Phase 1 — CNN Fundamentals

### Projects 1–5

| #     | Project                       | What you build                        | Main learning                                     | YouTube Build                                                                                   |
| ----- | ----------------------------- | ------------------------------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| **1** | Handwritten Digit Recognition | MNIST digit classifier                | CNN basics, Conv2D, pooling, CrossEntropy         | [CNN with PyTorch for MNIST Digit Classification](https://www.youtube.com/watch?v=deLp7Bjusjo)  |
| **2** | CIFAR-10 Classifier           | Airplane/car/bird/cat/etc. classifier | RGB CNNs, deeper networks, multiclass training    | [Image Classification CNN in PyTorch](https://www.youtube.com/watch?v=CtzfbUwrYGI)              |
| **3** | Playing Card Classifier       | Recognize playing cards               | Custom datasets, transforms, real-image inference | [Build Your First PyTorch Model – Playing Cards](https://www.youtube.com/watch?v=tHL5STNJKag)   |
| **4** | ResNet-18 Classifier          | Classification with ResNet            | Residual connections, deeper CNN architectures    | [Image Classification Using ResNet-18 and PyTorch](https://www.youtube.com/watch?v=mn5QDKQ54dQ) |
| **5** | Transfer-Learning Classifier  | Fine-tune pretrained vision model     | Pretrained weights, freezing/unfreezing           | [Transfer Learning in PyTorch](https://www.youtube.com/watch?v=MOAkIl27gh0)                     |

These cover the important ideas from the original first ten without repeatedly building essentially the same classifier. Your original Projects 1–10 were primarily designed to establish the PyTorch classification pipeline. 

### After Project 5

You should understand:

```text
Image
  ↓
Transforms
  ↓
Dataset
  ↓
DataLoader
  ↓
CNN
  ↓
Forward Pass
  ↓
Loss
  ↓
Backpropagation
  ↓
Optimizer
  ↓
Validation
  ↓
Prediction
```

---

# Phase 2 — Real-World Classification

### Projects 6–9

| #     | Project                         | What you build                     | Main learning                                | YouTube Build                                                                                       |
| ----- | ------------------------------- | ---------------------------------- | -------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| **6** | Cassava Disease Detector        | Plant disease classifier           | Augmentation, imbalance, real-world datasets | [Cassava Leaf Disease Detection – PyTorch](https://www.youtube.com/watch?v=R7fKjr4gtSc)             |
| **7** | Satellite Land-Cover Classifier | Forest/urban/water/etc. classifier | Remote sensing, satellite imagery            | [Sentinel-2 Land Cover Classification](https://www.youtube.com/watch?v=8gn-Sg9GzoM)                 |
| **8** | Traffic Sign Classifier         | Recognize road signs               | Real-world multiclass CV                     | [Traffic Sign Classification Using PyTorch](https://www.youtube.com/watch?v=psge_CGO5mE)            |
| **9** | Classification + Deployment     | Train and expose a classifier      | Training → inference → deployment            | [Full ML Project: Train & Deploy a PyTorch Classifier](https://www.youtube.com/watch?v=Gx_I2y3L8is) |

The original Projects 11–20 contain many useful applications, but most still use the same image-classification/transfer-learning foundation. 

---

# Phase 3 — Object Detection

### Projects 10–12

## 10. Bounding-Box Detector from Scratch

**Build:** Detect and localize an object yourself.

Learn:

* bounding-box coordinates
* localization
* classification + regression
* custom loss
* IoU basics

```text
Image
   ↓
CNN Backbone
   ↓
Features
   ↓
 ┌───────────────┐
 ↓               ↓
Class          Bounding Box
              x,y,w,h
```

**YouTube:** [Simple Object Detection with a CNN from Scratch – PyTorch](https://www.youtube.com/watch?v=l0w-neGG2R8)

---

## 11. Faster R-CNN Custom Detector

Learn:

* object detection datasets
* bounding boxes
* Region Proposal Network
* ROI heads
* classification
* box regression
* fine-tuning

**YouTube:** [Faster R-CNN on Custom Dataset Using PyTorch](https://www.youtube.com/watch?v=xYd95gppJ-0)

---

## 12. Real-Time Object Detector

Take your detector into video.

```text
Camera
 ↓
Frame
 ↓
Detector
 ↓
Bounding Boxes
 ↓
OpenCV
 ↓
Display
```

Learn:

* OpenCV + PyTorch
* video frames
* inference mode
* confidence thresholds
* real-time processing

**YouTube:** [Object Detection with Faster R-CNN and PyTorch](https://www.youtube.com/watch?v=8FV9GpS59Fs)

The original Projects 21–24 follow this same localization-to-detection progression. 

---

# Phase 4 — Image Segmentation

### Projects 13–17

| #      | Project            | Problem                   | Main learning                                      | YouTube Build                                                                           |
| ------ | ------------------ | ------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------------------- |
| **13** | U-Net Segmentation | Binary pixel segmentation | Encoder-decoder, skip connections                  | [PyTorch Image Segmentation with U-Net](https://www.youtube.com/watch?v=IHq1t7NxS8k)    |
| **14** | Multiclass U-Net   | Multiple pixel classes    | Multiclass masks, segmentation loss                | [Multiclass Image Segmentation – U-Net](https://www.youtube.com/watch?v=W8lX3Ekao4g)    |
| **15** | DeepLabV3          | Scene/road segmentation   | Dilated convolution, semantic segmentation         | [PyTorch DeepLabV3](https://www.youtube.com/watch?v=9e2x4dDRB-k)                        |
| **16** | Mask R-CNN         | Individual object masks   | Detection + instance segmentation                  | [Mask R-CNN Fine-Tuning Using PyTorch](https://www.youtube.com/watch?v=vV9L71hK-RE)     |
| **17** | SegFormer          | Transformer segmentation  | Transformer backbone, modern semantic segmentation | [SegFormer Semantic Segmentation Tutorial](https://www.youtube.com/watch?v=N-1_rt5kKN0) |

Here it is worth keeping several projects because **U-Net, DeepLabV3, Mask R-CNN and SegFormer are genuinely different approaches**, not simply different datasets. 

---

# Phase 5 — Tracking, OCR & Representation Learning

### Projects 18–21

## 18. YOLO + DeepSORT Multi-Object Tracking

Build:

```text
Video
 ↓
YOLO Detector
 ↓
Bounding Boxes
 ↓
Appearance Features
 ↓
DeepSORT
 ↓
Object IDs
 ↓
Track objects across frames
```

Learn:

* detection
* tracking
* object IDs
* association
* motion
* video inference

**YouTube:** [Object Tracking using DeepSORT & YOLOv5](https://www.youtube.com/watch?v=GA0zhpSQ9Gw)

---

## 19. Handwritten Word Recognition

Go beyond MNIST.

```text
Handwriting Image
       ↓
      CNN
       ↓
Visual Features
       ↓
    RNN/LSTM
       ↓
      CTC
       ↓
      Text
```

Learn:

* OCR
* CNN features
* sequence models
* CTC loss
* variable-length text

**YouTube:** [Step-by-Step Handwriting Words Recognition with PyTorch](https://www.youtube.com/watch?v=N-AuM3_8IrA)

---

## 20. Siamese Image Similarity

Build:

```text
Image A → CNN → Embedding A
                    ↓
                 Distance
                    ↑
Image B → CNN → Embedding B
```

Applications:

* face verification
* duplicate images
* product similarity
* visual search

Learn:

* embeddings
* similarity
* distance metrics
* metric learning
* contrastive ideas

**YouTube:** [PyTorch Siamese Networks – Full Implementation](https://www.youtube.com/watch?v=9hLcBgnY7cs)

---

## 21. Transformer Image Captioning

Build:

```text
Image
 ↓
Vision Encoder
 ↓
Visual Tokens
 ↓
Transformer Decoder
 ↓
"A dog running through grass"
```

Learn:

* vision-language systems
* image embeddings
* transformers
* decoding
* sequence generation

**YouTube:** [Captioning Images with a Transformer from Scratch](https://www.youtube.com/watch?v=SLta_XCHf5E)

These specialized problems appear in the original roadmap as tracking, OCR, similarity and captioning projects. 

---

# Phase 6 — Representation & Modern Vision

### Projects 22–25

## 22. Convolutional Autoencoder

Build:

```text
Image
 ↓
Encoder
 ↓
Latent Representation
 ↓
Decoder
 ↓
Reconstructed Image
```

Learn:

* encoder/decoder architecture
* latent representation
* reconstruction loss
* unsupervised representation learning

**YouTube:** [Autoencoder in PyTorch – Theory & Implementation](https://www.youtube.com/watch?v=zp8clK9yCro)

---

## 23. Visual Anomaly Detection

Build a model that learns what **normal** looks like.

```text
Normal Image
     ↓
 Autoencoder
     ↓
Reconstruction

Original vs Reconstruction
           ↓
      Error Score
           ↓
Normal / Anomaly
```

Applications:

* manufacturing defects
* damaged products
* quality inspection
* unusual medical imagery

**YouTube:** [Anomaly Detection with Deep-Learning Autoencoders](https://www.youtube.com/watch?v=gBph9HFsTmk)

---

## 24. Vision Transformer from Scratch

This one is especially important.

```text
Image
 ↓
Patches
 ↓
Patch Embeddings
 ↓
Position Embeddings
 ↓
Multi-Head Attention
 ↓
Transformer Encoder
 ↓
Classification Head
```

Learn:

* image patches
* embeddings
* self-attention
* multi-head attention
* transformer encoders
* classification tokens

**YouTube:** [Vision Transformer From Scratch with PyTorch](https://www.youtube.com/watch?v=7o1jpvapaT0)

---

# 25. GAN from Scratch

Finish the small-project series by learning generative vision.

```text
Random Noise
     ↓
 Generator
     ↓
Fake Image
     ↓
Discriminator ← Real Image
     ↓
Real / Fake
```

Learn:

* generator
* discriminator
* adversarial loss
* alternating optimization
* training instability
* image generation
Tube:** [Building a GAN From Scratch With PyTorch](https://www.youtube.com/watch?v=_pIMdDWK5sc)
