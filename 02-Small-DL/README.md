## How actually study these

Do **not** simply reproduce 50 YouTube repositories. That creates the illusion of skill.

For each project use this process:

**1. Watch the tutorial once.**

Understand the architecture rather than typing everything.

**2. Build alongside the tutorial.**

Implement the entire training pipeline.

**3. Delete/close the tutorial.**

Rebuild the important parts yourself.

**4. Change something meaningful.**

For example, for Cats vs Dogs:

```text
Tutorial:
Cats vs Dogs
      ↓
Your version:
Cats vs Dogs vs Horses vs Birds
```

For U-Net:

```text
Tutorial:
Car segmentation
      ↓
Your version:
Road / medical / satellite segmentation
```

For Faster R-CNN:

```text
Tutorial:
Wheat detection
      ↓
Your version:
PPE / vehicles / products
```

**5. Every repository should contain:**

```text
project/
├── data/
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── notebooks/
├── checkpoints/
├── requirements.txt
├── config.yaml
└── README.md
```

And your README should show:

```text
Problem
Dataset
Architecture
Training
Loss Function
Metrics
Results
Example Predictions
Errors / Failure Cases
How to Run
What I Learned
```
# PyTorch Computer Vision — 50 Project Course

## Phase 1 — CNN Fundamentals

### Projects 1–10

These should be small. The goal is to understand `Dataset`, `DataLoader`, tensors, training loops, loss, optimizers, CNNs, evaluation, and inference.

| #      | Project                            | What you build                      | Main learning                            | YouTube build                                                                   |
| ------ | ---------------------------------- | ----------------------------------- | ---------------------------------------- | ------------------------------------------------------------------------------- |
| **1**  | Handwritten Digit Recognition      | MNIST digit classifier              | First CNN, Conv2D, pooling, CrossEntropy | **CNN with PyTorch for MNIST Digit Classification from Scratch** ([YouTube][2]) |
| **2**  | Fashion Classifier                 | Fashion-MNIST clothes classifier    | Multiclass CNN, normalization            | **Fashion MNIST – Image Classification CNN** ([YouTube][3])                     |
| **3**  | CIFAR-10 Classifier                | Classify airplane/car/bird/cat/etc. | RGB CNNs, multiclass training            | **Image Classification CNN in PyTorch** ([YouTube][4])                          |
| **4**  | Cats vs Dogs                       | Binary animal classifier            | Binary classification, preprocessing     | **Image Classification with PyTorch: Cats vs Dogs** ([YouTube][5])              |
| **5**  | Multiclass Animal/Faces Classifier | Custom image dataset                | Custom `Dataset`, transforms             | **PyTorch Image Classification – Animals/Faces** ([YouTube][6])                 |
| **6**  | Playing Card Classifier            | Recognize playing cards             | Real custom data, inference              | **Build Your First PyTorch Model – Playing Cards** ([YouTube][7])               |
| **7**  | Custom Image Classifier            | Your own categories                 | Dataset organization, CNN pipeline       | **Image Classification Using PyTorch and CNN** ([YouTube][8])                   |
| **8**  | ResNet-18 Classifier               | Classification with ResNet          | Residual networks                        | **Image Classification Using ResNet-18 and PyTorch** ([YouTube][9])             |
| **9**  | Transfer-Learning Classifier       | Fine-tune pretrained vision model   | Freeze/unfreeze layers                   | **Image Classification using Transfer Learning in PyTorch** ([YouTube][10])     |
| **10** | DenseNet Classifier                | Classification with DenseNet        | Feature reuse, pretrained architectures  | **Image Classification using PyTorch with DenseNet** ([YouTube][11])            |

### After Project 10 you should understand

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

Do not move on if that pipeline still feels magical.

---

# Phase 2 — Real-World Image Classification

### Projects 11–20

Now stop using only toy datasets.

| #      | Project                         | Problem                             | Main learning                               | YouTube build                                                                         |
| ------ | ------------------------------- | ----------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------- |
| **11** | EfficientNet Custom Classifier  | Custom categories                   | EfficientNet, compound scaling, fine-tuning | **EfficientNet on Custom Dataset** ([YouTube][12])                                    |
| **12** | Paddy Leaf Disease Recognition  | Agricultural disease classification | Transfer learning on real data              | **PyTorch Paddy Leaf Image Classification** ([YouTube][13])                           |
| **13** | Cassava Disease Detector        | Diseased leaf classification        | Data augmentation, real-world imbalance     | **Cassava Leaf Disease Detection – PyTorch** ([YouTube][14])                          |
| **14** | Brain Tumor MRI Classifier      | Tumor/no-tumor classification       | Medical image preprocessing + CNN           | **Brain Tumor Classifier in Python with PyTorch** ([YouTube][15])                     |
| **15** | Pneumonia X-Ray Detector        | X-ray classification                | Binary medical classification               | **Detecting Pneumonia from Chest X-Ray Images with PyTorch** ([YouTube][16])          |
| **16** | Melanoma Classifier             | Skin lesion classification          | Medical datasets, transfer learning         | **PyTorch Melanoma Classifier series** ([YouTube][17])                                |
| **17** | Satellite Land-Cover Classifier | Forest/land-cover recognition       | Remote sensing + CNN                        | **Sentinel-2 Land Cover Classification with PyTorch** ([YouTube][18])                 |
| **18** | Crop Image Classifier           | Crop-type classification            | Full end-to-end data pipeline               | **Crop Image Classification with PyTorch** ([YouTube][19])                            |
| **19** | Traffic Sign Classifier         | Recognize road signs                | Autonomous-driving CV basics                | **Traffic Sign Classification Using Deep Learning/PyTorch** ([YouTube][20])           |
| **20** | Pneumonia Model + Deployment    | Train and expose a real model       | Training → inference → deployment           | **Full ML Project: Train & Deploy a Pneumonia Classifier in PyTorch** ([YouTube][21]) |

Projects **1–20** give you a strong image-classification base.

---

# Phase 3 — Detection & Segmentation

### Projects 21–30

This completes your requested **30 smaller/core PyTorch CV projects**.

## Detection

| #      | Project                            | Problem                      | Main learning                               | YouTube build                                                                 |
| ------ | ---------------------------------- | ---------------------------- | ------------------------------------------- | ----------------------------------------------------------------------------- |
| **21** | Bounding-Box Detector from Scratch | Detect + localize one object | Bounding boxes, regression + classification | **Simple Object Detection with a CNN from Scratch – PyTorch** ([YouTube][22]) |
| **22** | Faster R-CNN Custom Detector       | Train on your own objects    | RPN, ROI heads, detection datasets          | **Faster R-CNN on Custom Dataset Using PyTorch** ([YouTube][23])              |
| **23** | Wheat Detector                     | Detect wheat heads           | Fine-tuning Faster R-CNN                    | **Faster-RCNN Fine-Tuning with PyTorch** ([YouTube][24])                      |
| **24** | Real-Time Object Detector          | Webcam/video detection       | PyTorch + OpenCV inference                  | **Object Detection with Faster R-CNN and PyTorch** ([YouTube][25])            |

## Segmentation

| #      | Project                          | Problem                               | Main learning                     | YouTube build                                                        |
| ------ | -------------------------------- | ------------------------------------- | --------------------------------- | -------------------------------------------------------------------- |
| **25** | U-Net Image Segmentation         | Pixel-level segmentation              | Build U-Net from scratch          | **PyTorch Image Segmentation with U-NET** ([YouTube][26])            |
| **26** | Weed Multiclass Segmentation     | Identify multiple weed classes        | Multiclass segmentation           | **Multiclass Image Segmentation in PyTorch – U-Net** ([YouTube][27]) |
| **27** | Autonomous-Driving Segmentation  | Road/scene segmentation               | DeepLabV3, dilated convolution    | **PyTorch DeepLabV3 – Autonomous Driving** ([YouTube][28])           |
| **28** | Mask R-CNN Instance Segmentation | Detect individual objects + masks     | Detection + segmentation together | **Mask R-CNN Fine-Tuning Using PyTorch** ([YouTube][29])             |
| **29** | Custom Instance Segmentation     | Segment your own object classes       | Custom masks, Mask R-CNN          | **Instance Segmentation with Mask R-CNN / PyTorch** ([YouTube][30])  |
| **30** | Building Footprint Segmentation  | Segment buildings from aerial imagery | Geospatial semantic segmentation  | **PyTorch Geospatial Semantic Segmentation** ([YouTube][31])         |

At this point you have your **30 small/core projects**.

The progression is:

```text
Classification
   ↓
Transfer Learning
   ↓
Medical / Agricultural / Satellite CV
   ↓
Object Localization
   ↓
Object Detection
   ↓
Semantic Segmentation
   ↓
Instance Segmentation
```

---

# Phase 4 — Specialized Computer Vision

### Projects 31–40

Now the projects become more serious.

## 31. Lung Segmentation

**Build:** segment lungs from medical images with Mask R-CNN.

Learn:

* medical segmentation
* masks
* custom datasets
* Mask R-CNN
* evaluation

YouTube: **How I Trained Mask R-CNN for Lung Segmentation**. ([YouTube][32])

---

## 32. SegFormer Semantic Segmentation

Instead of CNN-only segmentation, move to transformer-based segmentation.

Learn:

* transformer vision backbone
* semantic segmentation
* Hugging Face/PyTorch ecosystem
* fine-tuning

YouTube: **SegFormer Tutorial: Master Semantic Segmentation**. ([YouTube][33])

---

## 33. DeepSORT Object Tracker

Build:

```text
Frame
 ↓
Detector
 ↓
Bounding boxes
 ↓
Appearance features
 ↓
DeepSORT
 ↓
Persistent IDs
```

Learn:

* detection vs tracking
* embeddings
* association
* unique IDs
* video inference

YouTube: **Deep SORT & Torchvision: Object Tracking**. ([YouTube][34])

---

## 34. YOLO + DeepSORT Multi-Object Tracking

Track cars/people over video.

Learn:

* object detection
* tracking
* ID assignment
* track persistence
* real-time inference

YouTube: **Object Tracking using DeepSORT & YOLOv5**. ([YouTube][35])

---

## 35. Handwritten Word Recognition

This is substantially more useful than another MNIST classifier.

Build:

```text
Handwriting image
      ↓
CNN
      ↓
Sequence representation
      ↓
RNN/LSTM
      ↓
CTC
      ↓
Text
```

YouTube: **Step-by-Step Handwriting Words Recognition with PyTorch**. ([YouTube][36])

---

## 36. CAPTCHA Recognition

Build a CRNN that reads characters from CAPTCHA images.

Learn:

* CNN
* recurrent layers
* sequence recognition
* CTC loss
* OCR

YouTube: **Captcha Recognition using PyTorch — Convolutional-RNN**. ([YouTube][37])

---

## 37. Siamese Image Similarity System

Input:

```text
Image A ─→ CNN ─→ Embedding A
                       ↓
                    Distance
                       ↑
Image B ─→ CNN ─→ Embedding B
```

Use it for:

* face verification
* duplicate-image detection
* product matching
* visual similarity

YouTube: **PyTorch Siamese Networks – Full Implementation**. ([YouTube][38])

---

## 38. CNN + LSTM Image Captioning

Input image:

> dog playing with ball

Learn:

* CNN encoder
* feature vectors
* embeddings
* LSTM decoder
* sequence generation

YouTube: **PyTorch Image Captioning Tutorial**. ([YouTube][39])

---

## 39. Transformer Image Captioning

Now rebuild image captioning using transformers.

Architecture:

```text
Image
 ↓
Vision Transformer Encoder
 ↓
Visual Tokens
 ↓
Transformer Decoder
 ↓
Caption
```

YouTube: **Captioning Images with a Transformer from Scratch – PyTorch**. ([YouTube][40])

---

## 40. Image Autoencoder

Train a network to reconstruct images.

```text
Image
 ↓
Encoder
 ↓
Latent Vector
 ↓
Decoder
 ↓
Reconstructed Image
```

Learn:

* latent spaces
* encoder/decoder
* reconstruction loss
* representation learning

YouTube: **Autoencoder in PyTorch – Theory & Implementation**. ([YouTube][41])

---

# Phase 5 — Generative & Modern Vision

### Projects 41–50

These are the projects I would consider the **advanced half** of the course.

## 41. Image Denoising Autoencoder

Take:

```text
Noisy image → Neural network → Clean image
```

Learn:

* convolutional autoencoders
* transpose convolution
* reconstruction
* image restoration

YouTube: **Deep CNN Autoencoder – Denoising Images**. ([YouTube][42])

---

## 42. Visual Anomaly Detection

Train mostly on normal images and identify unusual ones through reconstruction error.

Applications:

* manufacturing defects
* damaged products
* medical anomalies
* quality control

YouTube: **Anomaly Detection with Deep-Learning Autoencoders**. ([YouTube][43])

---

## 43. Variational Autoencoder — VAE

Build a generative latent-space model.

Learn:

* encoder
* μ and σ
* latent distributions
* reparameterization trick
* KL divergence
* image generation

YouTube: **Variational Autoencoder from Scratch in PyTorch**. ([YouTube][44])

---

## 44. GAN from Scratch

Build:

```text
Random Noise
     ↓
 Generator
     ↓
Fake Image
     ↓
Discriminator ← Real Image
```

Learn adversarial training.

YouTube: **Building a GAN From Scratch With PyTorch**. ([YouTube][45])

---

## 45. Custom Image GAN

Instead of MNIST, train a GAN using a real custom image dataset.

Learn:

* GAN datasets
* generator design
* discriminator design
* training instability
* image sampling

YouTube: **Custom GAN Image Generation with PyTorch**. ([YouTube][46])

---

## 46. Neural Style Transfer

Transform:

```text
Content Image + Style Image
          ↓
        Network
          ↓
Stylized Image
```

Learn:

* pretrained CNN features
* content loss
* style loss
* Gram matrices
* optimization

YouTube: **Neural Style Transfer — PyTorch Implementation**. ([YouTube][47])

---

## 47. Image Super-Resolution with SRGAN

Turn:

```text
Low-resolution image
        ↓
       SRGAN
        ↓
High-resolution image
```

Learn:

* upsampling
* perceptual loss
* adversarial loss
* GAN-based restoration

YouTube: **SRGAN Implementation on Custom Dataset**. ([YouTube][48])

---

# 48. Vision Transformer From Scratch

This one is important.

Build the actual ViT architecture:

```text
Image
 ↓
Patches
 ↓
Patch Embeddings
 ↓
Positional Embeddings
 ↓
Multi-Head Attention
 ↓
Transformer Encoder
 ↓
Classification Head
```

YouTube: **Building a Vision Transformer Model from Scratch with PyTorch**. ([YouTube][49])

---

# 49. VQ-VAE Image Generator

Move beyond a normal VAE.

Learn:

* discrete latent representations
* codebooks
* quantization
* encoder/decoder
* generative representation learning

YouTube: **Creating a Vector Quantized VAE From Scratch – PyTorch**. ([YouTube][50])

---

# 50. Diffusion Model From Scratch

Your final project.

Build an image-generation diffusion model in PyTorch.

Conceptually:

```text
Clean Image
 ↓
Add Noise
 ↓
More Noise
 ↓
More Noise
 ↓
Pure Noise

TRAIN MODEL

Pure Noise
 ↓
Denoise
 ↓
Denoise
 ↓
Denoise
 ↓
Generated Image
```

You'll learn:

* forward diffusion
* reverse diffusion
* noise schedules
* timestep embeddings
* U-Net-like denoisers
* image generation

YouTube: **Generative Image Diffusion from Scratch – PyTorch**. ([YouTube][51])

---

# The complete 50-project path

Your roadmap now becomes:

```text
LEVEL 1 — PYTORCH + CNN
01 MNIST
02 Fashion-MNIST
03 CIFAR-10
04 Cats vs Dogs
05 Multiclass Animals
06 Playing Cards
07 Custom Image Dataset
08 ResNet
09 Transfer Learning
10 DenseNet

             ↓

LEVEL 2 — REAL DATA
11 EfficientNet
12 Paddy Disease
13 Cassava Disease
14 Brain Tumor
15 Pneumonia
16 Melanoma
17 Satellite Land Cover
18 Crop Classification
19 Traffic Signs
20 Pneumonia + Deployment

             ↓

LEVEL 3 — DETECTION & SEGMENTATION
21 CNN Bounding-Box Detection
22 Faster R-CNN Custom
23 Wheat Detection
24 Real-Time Faster R-CNN
25 U-Net
26 Multiclass U-Net
27 DeepLabV3
28 Mask R-CNN
29 Custom Instance Segmentation
30 Satellite Building Segmentation

             ↓

LEVEL 4 — SPECIALIZED CV
31 Lung Segmentation
32 SegFormer
33 DeepSORT
34 YOLO + DeepSORT
35 Handwriting Recognition
36 CAPTCHA OCR
37 Siamese Networks
38 CNN + LSTM Captioning
39 Transformer Captioning
40 Autoencoder

             ↓

LEVEL 5 — GENERATIVE / MODERN CV
41 Denoising Autoencoder
42 Anomaly Detection
43 VAE
44 GAN
45 Custom GAN
46 Neural Style Transfer
47 SRGAN
48 Vision Transformer
49 VQ-VAE
50 Diffusion Model
```



That turns the **50 YouTube tutorials into an actual Computer Vision PyTorch course**, rather than 50 videos sitting in a playlist.

[1]: https://docs.pytorch.org/tutorials/index.html?utm_source=chatgpt.com "Welcome to PyTorch Tutorials"
[2]: https://www.youtube.com/watch?v=deLp7Bjusjo&utm_source=chatgpt.com "CNN with PyTorch for MNIST Digit Classification from scratch ..."
[3]: https://www.youtube.com/watch?v=sb2tm3pu17k&utm_source=chatgpt.com "DL Project 6. Fashion MNIST - Image Classification CNN"
[4]: https://www.youtube.com/watch?v=CtzfbUwrYGI&utm_source=chatgpt.com "Image Classification CNN in PyTorch"
[5]: https://www.youtube.com/watch?v=fHGab6Msj-Y&utm_source=chatgpt.com "Image Classification with PyTorch: Cats vs. Dogs | Machine ..."
[6]: https://www.youtube.com/watch?v=NvC035A4LUw&utm_source=chatgpt.com "PyTorch Tutorial 2 - Image Classification | Animals Faces ..."
[7]: https://www.youtube.com/watch?v=tHL5STNJKag&utm_source=chatgpt.com "Build Your First Pytorch Model In Minutes! [Tutorial + Code]"
[8]: https://www.youtube.com/watch?v=cJpwQJp9flU&utm_source=chatgpt.com "Image Classification Using Pytorch and Convolutional Neural ..."
[9]: https://www.youtube.com/watch?v=mn5QDKQ54dQ&utm_source=chatgpt.com "L-5 | Image Classification Using ResNet-18 and Pytorch"
[10]: https://www.youtube.com/watch?v=MOAkIl27gh0&utm_source=chatgpt.com "Image Classification using Transfer Learning in PyTorch"
[11]: https://www.youtube.com/watch?v=aOMLDcT3jh0&utm_source=chatgpt.com "Image Classification using Pytorch with DenseNet - Part 1"
[12]: https://www.youtube.com/watch?v=fCtMf6qHtdk&utm_source=chatgpt.com "EfficientNet on Custom Dataset | Image Classification Using ..."
[13]: https://www.youtube.com/watch?v=v5DKrnWyNRo&utm_source=chatgpt.com "PyTorch Image Classification on Kaggle Paddy Leaf Image ..."
[14]: https://www.youtube.com/watch?v=R7fKjr4gtSc&utm_source=chatgpt.com "Pytorch Complete Tutorial | Cassava Leaf Disease Detection ..."
[15]: https://www.youtube.com/watch?v=mGJ6OZmR-Xk&utm_source=chatgpt.com "Brain Tumor Classifier in Python - Machine Learning Project"
[16]: https://www.youtube.com/watch?v=XI49ACP71Ck&utm_source=chatgpt.com "Detecting Pneumonia from Chest X-Ray images with PyTorch"
[17]: https://www.youtube.com/watch?v=OB5naG_9c8Q&utm_source=chatgpt.com "PyTorch Melanoma Classifier 2: Downloading/Processing Data"
[18]: https://www.youtube.com/watch?v=8gn-Sg9GzoM&utm_source=chatgpt.com "Classifying Land Cover with Deep Learning: Sentinel-2 ..."
[19]: https://www.youtube.com/watch?v=i9xpKw9fqcs&utm_source=chatgpt.com "Crop Image Classification with Deep Learning | End-to-End ..."
[20]: https://www.youtube.com/watch?v=psge_CGO5mE&utm_source=chatgpt.com "DAY 08 - Traffic sign classification using Deep learning"
[21]: https://www.youtube.com/watch?v=Gx_I2y3L8is&utm_source=chatgpt.com "Full Machine Learning Project: Train & Deploy a Pneumonia ..."
[22]: https://www.youtube.com/watch?v=l0w-neGG2R8&utm_source=chatgpt.com "Simple Object Detection with a CNN (From Scratch): Pytorch ..."
[23]: https://www.youtube.com/watch?v=xYd95gppJ-0&utm_source=chatgpt.com "Faster R-CNN on custom dataset Using Pytorch"
[24]: https://www.youtube.com/watch?v=qC4yEiJOJtM&utm_source=chatgpt.com "Faster-RCNN finetuning with PyTorch. Object detection using ..."
[25]: https://www.youtube.com/watch?v=8FV9GpS59Fs&utm_source=chatgpt.com "Object Detection with Faster R-CNN and PyTorch"
[26]: https://www.youtube.com/watch?v=IHq1t7NxS8k&utm_source=chatgpt.com "PyTorch Image Segmentation Tutorial with U-NET: everything ..."
[27]: https://www.youtube.com/watch?v=W8lX3Ekao4g&utm_source=chatgpt.com "Multiclass Image Segmentation in PyTorch | U-Net Tutorial"
[28]: https://www.youtube.com/watch?v=9e2x4dDRB-k&utm_source=chatgpt.com "PyTorch implementation of DeepLabV3 | Semantic ..."
[29]: https://www.youtube.com/watch?v=vV9L71hK-RE&utm_source=chatgpt.com "Mask RCNN finetuning using PyTorch. PennFudan dataset. ..."
[30]: https://www.youtube.com/watch?v=2w7Enf0Lo9A&utm_source=chatgpt.com "Instance Segmentation with Mask RCNN (Intro to Computer ..."
[31]: https://www.youtube.com/watch?v=Ac20oEYYdMM&utm_source=chatgpt.com "PyTorch/Python/R Geospatial Semantic Segmentation ..."
[32]: https://www.youtube.com/watch?v=txTNksZityI&utm_source=chatgpt.com "How I Trained Mask R-CNN for Lung Segmentation"
[33]: https://www.youtube.com/watch?v=N-1_rt5kKN0&utm_source=chatgpt.com "SegFormer Tutorial: Master Semantic Segmentation | Step-by ..."
[34]: https://www.youtube.com/watch?v=GkZRKaQZ_ys&utm_source=chatgpt.com "Deep SORT & Torchvision: Mastering Object Tracking for Real ..."
[35]: https://www.youtube.com/watch?v=GA0zhpSQ9Gw&utm_source=chatgpt.com "Object Tracking using Deepsort & Yolo v5 | iNeuron"
[36]: https://www.youtube.com/watch?v=N-AuM3_8IrA&utm_source=chatgpt.com "Step-By-Step Handwriting Words Recognition With PyTorch"
[37]: https://www.youtube.com/watch?v=IcLEJB2pY2Y&utm_source=chatgpt.com "Captcha recognition using PyTorch (Convolutional-RNN + ..."
[38]: https://www.youtube.com/watch?v=9hLcBgnY7cs&utm_source=chatgpt.com "14 PyTorch tutorial - How to create Siamese Networks and ..."
[39]: https://www.youtube.com/watch?v=y2BaTt1fxJU&utm_source=chatgpt.com "Pytorch Image Captioning Tutorial"
[40]: https://www.youtube.com/watch?v=SLta_XCHf5E&utm_source=chatgpt.com "Captioning Images with a Transformer, from Scratch! PyTorch ..."
[41]: https://www.youtube.com/watch?v=zp8clK9yCro&utm_source=chatgpt.com "Autoencoder In PyTorch - Theory & Implementation"
[42]: https://www.youtube.com/watch?v=En4dZh51Tic&utm_source=chatgpt.com "Deep CNN Autoencoder - Denoising Image | Deep Learning ..."
[43]: https://www.youtube.com/watch?v=gBph9HFsTmk&utm_source=chatgpt.com "Anomaly Detection Deep Learning | Convolutional ..."
[44]: https://www.youtube.com/watch?v=VELQT1-hILo&utm_source=chatgpt.com "Variational Autoencoder from scratch in PyTorch"
[45]: https://www.youtube.com/watch?v=_pIMdDWK5sc&utm_source=chatgpt.com "Building a GAN From Scratch With PyTorch | Theory + ..."
[46]: https://www.youtube.com/watch?v=wU49QKOhvRQ&utm_source=chatgpt.com "Custom GAN Image Generation with PyTorch | Build & Train ..."
[47]: https://www.youtube.com/watch?v=c3kL9yFGUOY&utm_source=chatgpt.com "Neural Style Transfer : From Theory to Pytorch Implementation"
[48]: https://www.youtube.com/watch?v=rVtJxfYVLrQ&utm_source=chatgpt.com "SRGAN Implementation on Custom dataset | Super ..."
[49]: https://www.youtube.com/watch?v=7o1jpvapaT0&utm_source=chatgpt.com "Building a Vision Transformer Model from Scratch with PyTorch"
[50]: https://www.youtube.com/watch?v=ZNRNddl9owI&utm_source=chatgpt.com "Creating a Vector Quantized VAE from Scratch! PyTorch Deep ..."
[51]: https://www.youtube.com/watch?v=8SVV1FGFtik&utm_source=chatgpt.com "Generative Image Diffusion from Scratch! PyTorch Deep ..."
