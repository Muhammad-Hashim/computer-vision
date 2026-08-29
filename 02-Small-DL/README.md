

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



| #      | Project / Notebook Title                    | Main technique                                      | What you build                                                         | Video                                                                                                                                                            | Max time |
| ------ | ------------------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------: |
| **01** | `01-handwritten-digit-recognition.ipynb`    | Basic CNN                                           | MNIST digit classifier from scratch                                    | [MNIST CNN tutorial](https://www.youtube.com/watch?v=deLp7Bjusjo&utm_source=chatgpt.com)                                                                         |   **6h** |
| **02** | `02-cifar-10-classifier.ipynb`              | Deeper RGB CNN + BatchNorm                          | 10-class CIFAR classifier                                              | [CIFAR-10 PyTorch tutorial](https://www.youtube.com/watch?v=CtzfbUwrYGI&utm_source=chatgpt.com)                                                                  |  **10h** |
| **03** | `03-overfitting-regularization-lab.ipynb`   | Dropout, weight decay, augmentation, early stopping | Intentionally overfit a CNN, then fix it                               | [Your CV course playlist](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSgmWYoSpY_2EJzPJjkke4Az&utm_source=chatgpt.com)                                       |   **8h** |
| **04** | `04-transfer-learning-classifier.ipynb`     | Transfer learning                                   | Fine-tune pretrained ImageNet network on custom classes                | [Transfer-learning tutorial](https://www.youtube.com/watch?v=MOAkIl27gh0&utm_source=chatgpt.com)                                                                 |   **8h** |
| **05** | `05-custom-dataset-classifier.ipynb`        | Custom Dataset/DataLoader + imbalance               | Build classifier using your own collected images                       | [Playing-card custom dataset example](https://www.youtube.com/watch?v=tHL5STNJKag&utm_source=chatgpt.com)                                                        |  **12h** |
| **06** | `06-resnet-from-scratch.ipynb`              | Residual learning                                   | Implement residual blocks and ResNet yourself                          | [ResNet from scratch search](https://www.youtube.com/results?search_query=PyTorch+ResNet+implementation+from+scratch+Aladdin+Persson&utm_source=chatgpt.com)     |  **10h** |
| **07** | `07-mobilenet-efficient-cnn.ipynb`          | Depthwise-separable convolution                     | Build a lightweight CNN and compare parameters/FPS                     | [MobileNet PyTorch tutorial search](https://www.youtube.com/results?search_query=MobileNet+from+scratch+PyTorch+tutorial&utm_source=chatgpt.com)                 |  **10h** |
| **08** | `08-vision-transformer-from-scratch.ipynb`  | Self-attention / Transformer                        | ViT using patches, embeddings, MHA and CLS token                       | [Vizuara ViT from scratch](https://www.youtube.com/watch?v=DdsVwTodycw&utm_source=chatgpt.com)                                                                   |  **16h** |
| **09** | `09-object-localization-from-scratch.ipynb` | Bounding-box regression                             | Predict class + one object's `(x,y,w,h)` yourself                      | [Bounding-box detector tutorial](https://www.youtube.com/watch?v=l0w-neGG2R8&utm_source=chatgpt.com)                                                             |  **12h** |
| **10** | `10-faster-r-cnn-detector.ipynb`            | Two-stage detection / RPN                           | Train Faster R-CNN on custom objects                                   | [Faster R-CNN custom dataset](https://www.youtube.com/watch?v=xYd95gppJ-0&utm_source=chatgpt.com)                                                                |  **16h** |
| **11** | `11-yolo-custom-detector.ipynb`             | One-stage detection                                 | Train real-time custom YOLO detector                                   | [YOLO custom detection tutorial](https://www.youtube.com/watch?v=gRAyOPjQ9_s&utm_source=chatgpt.com)                                                             |  **12h** |
| **12** | `12-detr-object-detector.ipynb`             | Transformer detection + object queries              | Transformer-based object detector                                      | [DETR tutorial search](https://www.youtube.com/results?search_query=DETR+object+detection+PyTorch+tutorial&utm_source=chatgpt.com)                               |  **20h** |
| **13** | `13-unet-segmentation.ipynb`                | Encoder-decoder + skip connections                  | Binary pixel-level segmentation                                        | [U-Net PyTorch tutorial](https://www.youtube.com/watch?v=IHq1t7NxS8k&utm_source=chatgpt.com)                                                                     |  **16h** |
| **14** | `14-deeplabv3-segmentation.ipynb`           | Atrous/dilated convolution                          | Semantic scene segmentation                                            | [DeepLabV3 tutorial](https://www.youtube.com/watch?v=9e2x4dDRB-k&utm_source=chatgpt.com)                                                                         |  **14h** |
| **15** | `15-mask-r-cnn-instance-segmentation.ipynb` | Detection + instance masks                          | Separate individual objects with their own masks                       | [Mask R-CNN tutorial](https://www.youtube.com/watch?v=vV9L71hK-RE&utm_source=chatgpt.com)                                                                        |  **18h** |
| **16** | `16-segformer-segmentation.ipynb`           | Transformer segmentation                            | Modern transformer semantic segmentation                               | [SegFormer tutorial](https://www.youtube.com/watch?v=N-1_rt5kKN0&utm_source=chatgpt.com)                                                                         |  **16h** |
| **17** | `17-multi-object-tracking.ipynb`            | YOLO + DeepSORT                                     | Detection → IDs → trajectories → counting                              | [DeepSORT + YOLO tutorial](https://www.youtube.com/watch?v=NhCQBQqTAhE&utm_source=chatgpt.com)                                                                   |  **16h** |
| **18** | `18-human-pose-estimation.ipynb`            | Keypoint estimation                                 | Detect body joints and calculate angles/poses                          | [Pose-estimation tutorials](https://www.youtube.com/results?search_query=human+pose+estimation+PyTorch+keypoints+tutorial&utm_source=chatgpt.com)                |  **14h** |
| **19** | `19-handwritten-word-recognition.ipynb`     | CNN + BiLSTM + CTC                                  | Image → character sequence → text                                      | [Handwriting recognition tutorial](https://www.youtube.com/watch?v=N-AuM3_8IrA&utm_source=chatgpt.com)                                                           |  **18h** |
| **20** | `20-siamese-image-verification.ipynb`       | Metric learning / contrastive loss                  | Decide whether two images represent the same identity/object           | [Siamese PyTorch tutorial](https://www.youtube.com/watch?v=9hLcBgnY7cs&utm_source=chatgpt.com)                                                                   |  **12h** |
| **21** | `21-anomaly-detection-autoencoder.ipynb`    | Unsupervised representation learning                | Learn normal images and detect unusual ones using reconstruction error | [Autoencoder PyTorch tutorial](https://www.youtube.com/watch?v=zp8clK9yCro&utm_source=chatgpt.com)                                                               |  **12h** |
| **22** | `22-clip-semantic-image-search.ipynb`       | Contrastive multimodal learning                     | Search images using either another image or text                       | [CLIP image-search tutorials](https://www.youtube.com/results?search_query=CLIP+semantic+image+search+Python+tutorial&utm_source=chatgpt.com)                    |  **14h** |
| **23** | `23-transformer-image-captioning.ipynb`     | Vision-language generation                          | Image → generated natural-language caption                             | [Transformer image captioning tutorial](https://www.youtube.com/watch?v=SLta_XCHf5E&utm_source=chatgpt.com)                                                      |  **18h** |
| **24** | `24-gan-image-generation.ipynb`             | Adversarial learning                                | Train generator vs discriminator to create images                      | [GAN from scratch tutorial](https://www.youtube.com/watch?v=_pIMdDWK5sc&utm_source=chatgpt.com)                                                                  |  **14h** |
| **25** | `25-diffusion-image-generation.ipynb`       | Diffusion / denoising                               | Add noise to images and train a model to reverse the process           | [Diffusion PyTorch tutorials](https://www.youtube.com/results?search_query=diffusion+model+from+scratch+PyTorch+computer+vision+tutorial&utm_source=chatgpt.com) |  **20h** |

