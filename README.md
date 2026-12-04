# Computer Vision: Learn by Building

**15 projects, 4 stages each, from pixels to vision-language models**

**For:** a software engineer who has watched the lectures (CNNs, attention, backprop) and now needs to *build*.
**Goal:** cover all of computer vision, every topic in the Vizuara "Computer vision from scratch" playlist plus the parts it skips, through projects you finish end to end.
**Fits with:** your AI roadmap. These projects replace the Deep Learning and Computer Vision projects there (D-2, C-0 to C-3) and lead into Multimodal (MM-08) and DocLens.

---

## 0. How this file works

### The four-stage pattern (every project uses it)

| Stage | Name | What you do | What you prove |
| --- | --- | --- | --- |
| **1** | **Build it end to end** | The simplest complete version: data → model → evaluation → saved model → API or demo. | You can ship a working system with a measured baseline. |
| **2** | **Go deep** | Open the black box. Implement the key pieces yourself and check them against the library. | You understand *why* it works, not only *that* it works. |
| **3** | **Go wide** | Try other architectures or methods on the *same* data and compare them fairly. | You can choose the right method with numbers. |
| **4** | **Make it real** | Robustness, deployment, scale, or a research-style study. | You can take it to production or extend it. |

Each stage starts with **"Before you start, you must be able to..."**. That is the entry check. If you cannot do it, go back to the project that teaches it (named in brackets).

Each stage ends with **"Done when"**: the exact test that says the stage is finished.

Each project ends with a **Gate**: tasks you do from a blank file, without notes, before moving on.

### How to use the lectures you collected (important)
You said you do not want to keep re-watching courses. So the playlist is a **reference, not a curriculum**:

1. Attempt the stage first, using the steps and the paper or book.
2. Only when you are stuck for more than about an hour, watch **the one lecture** listed for that stage, at 1.5x, and stop as soon as you are unblocked.
3. Never watch a lecture before you have tried. Watching first gives you the feeling of knowing without the skill.

Each stage lists its matching lecture(s) under **Lecture**. The full mapping of every lecture is in Section 18.

### Rules that apply to every project
- **Evaluation first.** Split the data and write the metric before you build the model.
- **Dumbest baseline next.** Record its score. Every later result is compared against it.
- **One change at a time.** Ablations change one thing; otherwise you learn nothing.
- **Look at failures.** In every stage, view at least 30 wrong predictions and group the causes.
- **Track everything.** Weights & Biases (or MLflow): config, seed, git commit, metrics, sample images.
- **If a stage takes less than half its time estimate, you skipped something.** Re-read the steps.

### README template for every project
```
Problem · Data (source, license, splits) · Baseline · Method · Results table
Ablations · Failure gallery (with causes) · What failed and why · How to run · Next steps
```

### Standard tools
PyTorch, torchvision, `timm` (pretrained backbones), `albumentations` (augmentation), OpenCV, Weights & Biases, `torchmetrics`, FastAPI, Docker, ONNX Runtime. Add others where a project names them.

### Compute
- Projects 1–5 run on a free Kaggle or Colab GPU with small image sizes.
- Projects 6–15 need a GPU more often. Use Kaggle (free weekly GPU hours), Colab, or rent a GPU by the hour for the big runs (detection, diffusion, VLMs).
- Keep images small (64–224 px) and datasets to subsets while developing. Scale up only for the final run.

### Datasets and licenses
Every dataset named here is public, but licenses differ (some are research-only). Check the license before using a dataset in anything commercial, and write the license in your README.

---

## 1. The map

| # | Project | Main skills | Key models | Weeks* |
| --- | --- | --- | --- | --- |
| 1 | Pixels to Predictions | Convolution, MLP, backprop, training loop | MLP, simple CNN | 1.5–2 |
| 2 | Plant Disease Classifier | End-to-end CV, training science, transfer learning, domain shift | Custom CNN, ResNet, EfficientNet | 3–4 |
| 3 | CNN Architecture Lab | Classic to efficient CNNs, NAS, edge deployment | AlexNet, VGG, GoogLeNet, ResNet, DenseNet, SqueezeNet, MobileNet, EfficientNet | 4 |
| 4 | Traffic Analytics | OpenCV, detection, multi-object tracking, labeling, real-time | MOG2, YOLO, SORT, ByteTrack | 4 |
| 5 | License Plate Recognition | Two-stage pipeline, OCR, CTC, synthetic data | YOLO, CRNN | 3 |
| 6 | Vision Transformers from Scratch | Attention, ViT, distillation, hierarchical transformers | ViT, DeiT, Swin | 4–5 |
| 7 | Object Detection Internals | Proposals, anchors, RPN, one-stage, set prediction | R-CNN, Fast/Faster R-CNN, YOLO, RetinaNet, DETR | 5 |
| 8 | Segmentation | Semantic, instance, promptable segmentation | U-Net, UNet++, Attention U-Net, Mask R-CNN, SAM | 4–5 |
| 9 | Video Understanding | Pose, temporal models, video transformers | Keypoint models, GRU, R(2+1)D, TimeSformer | 4 |
| 10 | Geometry and 3D Vision | Features, homography, calibration, depth, reconstruction | SIFT, RANSAC, SGBM, Depth Anything, COLMAP, NeRF / Gaussian splatting | 4 |
| 11 | Generative Vision | Anomaly detection, latent models, diffusion | Autoencoder, VAE, DDPM, latent diffusion | 5 |
| 12 | Self-Supervised Learning | Learning without labels | SimCLR, MAE, I-JEPA | 4 |
| 13 | Visual Search | Embeddings, metric learning, vector search | Triplet, ArcFace, FAISS, CLIP | 3 |
| 14 | Vision-Language Models | Contrastive pretraining, VLM building, fusion designs | CLIP, NanoVLM, LLaVA, Flamingo, VisualBERT | 5–6 |
| 15 | Capstone: Document Vision | Everything combined into DocLens | Layout detector, OCR, ColPali, VLM | 4–6 |

*Weeks assume about 20–25 focused hours a week. They are estimates.

### Dependencies (what must come before what)
```
P1 ─> P2 ─> P3 ─┬─> P4 ─> P5
                ├─> P6 ─┬─> P7 (DETR needs P6)
                │       ├─> P8 (SAM needs P6)
                │       ├─> P9 (TimeSformer needs P6)
                │       ├─> P12 (MAE / JEPA need P6) ─┐
                │       └─> P14 (VLMs need P6) <──────┤
                ├─> P10 (geometry; can start any time after P1)
                └─> P11 (diffusion U-Net easier after P8)
P13 needs P3 + P6 ──> P14 ──> P15 (also uses P5, P7, P8, P10)
```

### Fast lane to MM-08 (Multimodal Retrieval), about 5 months
P1 → P2 (stages 1–3) → P3 (stage 2) → P6 (stages 1–2) → P8 (stage 1) → P13 → P14 (stages 1–2) → P15.
Do the remaining projects and stages afterward.

### Fit with getting a job
Your AI roadmap still says: **Stages 1–2 (AI integration and AI systems) first, for employability.** Run these CV projects in parallel at a lower weekly load, or right after. A finished Project 2 (with an API and the domain-shift study) and Project 4 (real-time tracking) are both strong portfolio pieces for applied CV roles.

---

# PROJECT 1: Pixels to Predictions (1.5–2 weeks)

**The problem, in plain words:** Classify clothing images (Fashion-MNIST). The task is easy on purpose. The real point is to build every piece by hand once: convolution, a neural network, backpropagation and the training loop. This is the entry test you need, because you said you understand the flow but have forgotten backprop. If you pass the gate in under a week, move faster through the rest.

**Skills:** images as tensors · filters and convolution · output-size formula · MLP · softmax and cross-entropy · backprop · SGD · Dataset/DataLoader · train/val/test splits.
**Data:** a few of your own photos (Stage 1), Fashion-MNIST (Stages 2–4).

### Stage 1: Filters and convolution in NumPy (2–3 days)
**Before you start, you must be able to:** load an image as an array and explain height × width × channels.
**Steps:**
1. Load a photo, convert it to grayscale and to float in [0, 1]. Print its shape, dtype, min and max.
2. Write `conv2d(image, kernel, stride, padding)` with plain loops.
3. Apply hand-made kernels: Sobel x and y (edges), Gaussian blur, sharpen, box blur. Show the outputs side by side.
4. Compare against `cv2.filter2D`. They differ until you flip the kernel. Write down why: deep learning "convolution" is really cross-correlation.
5. Write the output-size formula `out = floor((in + 2p − k) / s) + 1`. Check it against your function for 10 combinations of size, kernel, stride and padding.
6. Extend to multi-channel input: an RGB image (3 in-channels) and 4 kernels (4 out-channels). Write down the weight shape `(out_ch, in_ch, k, k)` and count the parameters.

**Done when:** your conv matches OpenCV within 1e-6, the formula passes all 10 checks, and the multi-channel version produces the right shapes.
**Lecture:** "Introduction to filters and convolution" · "Input, output and filter dimensions in 2D convolution".

### Stage 2: An MLP from scratch with backprop (3–4 days)
**Before you start, you must be able to:** do matrix multiplication by hand and apply the chain rule to `f(g(x))`.
**Steps:**
1. Load Fashion-MNIST. Split train into train and validation (for example 50k/10k). Lock the test set away.
2. Normalize pixels using statistics from the **train split only**.
3. Build a 2-layer MLP in NumPy: `x → Linear → ReLU → Linear → softmax`.
4. Implement a numerically stable softmax with cross-entropy (subtract the max; use log-sum-exp).
5. Derive the backward pass on paper first. The key result: the gradient of cross-entropy with respect to the logits is `p − y`. Then code the gradients for every weight and bias.
6. **Gradient check:** compare your analytic gradients with finite differences on a tiny batch. Relative error should be under 1e-5.
7. Train with mini-batch SGD. Plot training and validation loss and accuracy per epoch.
8. Experiment: three learning rates, and with and without weight initialization scaling (He init). Explain each curve in one sentence.

**Done when:** the gradient check passes and test accuracy is about 85% or higher.
**Lecture:** "A simple neural network for computer vision".
**Read:** Prince, *Understanding Deep Learning*, the chapters on loss functions and backpropagation.

### Stage 3: PyTorch MLP vs CNN (2–3 days)
**Before you start, you must be able to:** explain what `loss.backward()` computes, using your Stage 2 code as the answer.
**Steps:**
1. Rebuild the MLP in PyTorch with your own `Dataset`, a `DataLoader` and a hand-written training loop (no high-level trainer).
2. Add the essentials: `model.train()` and `model.eval()`, `torch.no_grad()` for validation, saving the best checkpoint, fixed seeds, device handling.
3. Build a small CNN: two or three blocks of conv → ReLU → max-pool, then flatten → linear.
4. Compare MLP and CNN: parameter count, accuracy, training time.
5. Visualize the first-layer filters and the feature maps for one image. Write what the filters seem to detect.
6. Load the saved checkpoint in a fresh script and predict on 10 test images.

**Done when:** the CNN beats the MLP with fewer parameters, and the reload-and-predict script works.
**Lecture:** "Neural network for image classification".

### Stage 4: Convolution backward and speed (2 days)
**Before you start, you must be able to:** write a conv forward pass from memory (Stage 1).
**Steps:**
1. Implement conv forward with **im2col** (unfold patches into a matrix, then one matrix multiply).
2. Derive and implement the conv backward pass for weights and input.
3. Check the gradients against `torch.nn.functional.conv2d` with autograd.
4. Benchmark loops vs im2col vs PyTorch on the same input. Make a table.
5. Write half a page: "why weight sharing and pooling make CNNs better than MLPs for images" using your own numbers from Stage 3.

**Done when:** conv gradients match autograd, and the benchmark table is in the README.

### Gate (Project 1)
- From a blank file in 1 hour: a PyTorch CNN, DataLoader and full training and validation loop that trains.
- From memory: the output-size formula, and why the softmax cross-entropy gradient is `p − y`.
- Explain backprop through a 2-layer network out loud in 5 minutes.

---

# PROJECT 2: Plant Disease Classifier (3–4 weeks)

**The problem, in plain words:** A farmer photographs a leaf and the app names the disease. The hidden lesson: the popular dataset (PlantVillage) is lab photos of single leaves on plain backgrounds. Models score near 99% on it and then fail on real field photos. You will find this problem yourself and fix it. Finding problems like this is what applied CV engineers are paid for.

**Skills:** EDA and data cleaning · leakage and splits · augmentation · training a CNN · optimizers · LR schedules · batch norm · dropout and regularization · hyperparameter sweeps · transfer learning · error analysis · calibration · Grad-CAM · domain shift · deployment.
**Data:** PlantVillage (about 54k lab images, 38 classes) for training. PlantDoc (a few thousand real-world field images) as a "real world" test set; map the overlapping classes between the two.

### Stage 1: Build it end to end (1 week)
**Before you start, you must be able to:** write a training loop from a blank file (P1 gate).
**Steps:**
1. **EDA:** class counts, image sizes, color statistics, sample grid per class. Write 5 findings.
2. **Duplicates and leakage:** compute perceptual hashes (`imagehash`) and find near-duplicates. PlantVillage contains several photos of the same leaf. If near-duplicates land in both train and test, your score is inflated. Remove or group them before splitting.
3. **Split:** stratified train / validation / test (for example 70/15/15) after deduplication. Save the split lists to files so every experiment uses the same split.
4. **Preprocessing:** resize (for example 128 or 224), normalize with train statistics.
5. **Augmentation** (train only): random resized crop, flips, rotation, color jitter. Show a grid of augmented samples to check they still look like leaves.
6. **Model:** your P1 CNN, widened (4–5 conv blocks with batch norm).
7. Train. Track loss, accuracy and **macro-F1** (classes are imbalanced) in W&B.
8. **Compare two configurations** (for example small vs larger model, or with vs without augmentation).
9. **Error analysis:** confusion matrix; view 30 wrong predictions; group causes (similar diseases, healthy vs early disease, label noise).
10. Save the model (state dict and the class-name list together).
11. **API:** FastAPI `POST /predict` returns the top-3 classes with probabilities. Validate the file type and size.
12. **Frontend:** a simple upload page (plain HTML or Streamlit) that shows the image and the predictions.
13. Docker for the API and frontend.

**Done when:** the containerized app predicts on an uploaded photo, and the README has the two-config table and a failure gallery.
**Lecture:** "Neural network for image classification" if stuck on the training setup.

### Stage 2: Training science (1 week)
**Before you start, you must be able to:** explain what an optimizer does with a gradient, and what overfitting looks like on a loss curve.
**Steps:**
1. **Write your own optimizers** as `torch.optim.Optimizer` subclasses: SGD, SGD with momentum, RMSprop, Adam. Check each against PyTorch's version on the same seed (losses should match closely).
2. Train the same model with each optimizer. Plot the curves together. Write what each one does to the update.
3. **Learning rate:** run an LR range test (increase the LR each batch, plot loss, pick the steepest drop). Compare constant, step decay, cosine, and one-cycle schedules.
4. **Batch normalization:** train with and without it; try batch sizes 8 vs 64. Then reproduce the classic bug: forget `model.eval()` at test time and watch accuracy change. Explain running statistics.
5. **Regularization:** dropout rates, weight decay (L2 inside Adam vs decoupled AdamW), label smoothing, early stopping on validation loss. One change at a time.
6. **Sweep:** a W&B sweep (random or Bayesian) over learning rate, weight decay, dropout and augmentation strength, about 20 runs. Report which parameters mattered (W&B parameter importance).
7. **Backprop through batch norm (stretch):** derive and implement the BN backward pass and check it with autograd.

**Done when:** your optimizers match PyTorch, a table covers optimizers, schedules, BN and regularization, and the sweep report says which settings mattered.
**Lecture:** "Hyperparameter Tuning Like a Pro: W&B" · "Overfit prevention: Regularization, Dropout, Early Stopping, Batch Normalization".
**Read:** Karpathy, "A Recipe for Training Neural Networks" (https://karpathy.github.io/2019/04/25/recipe/). Adam (arXiv 1412.6980). Batch Normalization (arXiv 1502.03167). Prince, the chapters on fitting models and regularization.

### Stage 3: Transfer learning (4–5 days)
**Before you start, you must be able to:** explain what early vs late layers of a CNN learn (P1 Stage 3 filter visualization).
**Steps:**
1. Load a pretrained ResNet-18 and EfficientNet-B0 from `timm`.
2. **Feature extraction:** freeze the backbone, train only a new head.
3. **Full fine-tuning** with a small learning rate.
4. **Differential learning rates:** lower LR for early layers, higher for later layers and the head.
5. **Gradual unfreezing:** head first, then the last block, then everything.
6. **Data efficiency:** train scratch CNN vs fine-tuned ResNet on 5%, 25% and 100% of the training data. Plot accuracy against data size.
7. Compare epochs to reach 95% validation accuracy for each approach.

**Done when:** a table compares scratch, frozen, full fine-tune, differential LR and gradual unfreezing, plus the data-size plot.
**Lecture:** "Transfer learning: Pretrained embedding, fine-tuning, differential learning".

### Stage 4: Make it real (1 week)
**Before you start, you must be able to:** read a confusion matrix and explain precision vs recall per class.
**Steps:**
1. **Real-world test:** evaluate your best model on PlantDoc (overlapping classes only). Expect a large drop. Record it.
2. **Grad-CAM:** implement it (hooks on the last conv layer). Check whether the model looks at lesions or at the background. On PlantVillage it may use background cues.
3. **Fix the domain shift**, one method at a time, measuring PlantDoc accuracy after each: stronger augmentation (random backgrounds pasted behind segmented leaves, blur, lighting changes); CutMix or MixUp; a leaf-cropping step before classification; fine-tuning on a small labeled set of field images (keep a PlantDoc test split untouched).
4. **Calibration:** compute expected calibration error (ECE) and a reliability diagram. Apply temperature scaling on the validation set and re-measure.
5. **"I don't know":** reject low-confidence predictions and non-leaf images (test with random photos). Choose the threshold from a coverage-vs-accuracy curve.
6. **Test-time augmentation** (average over flips and crops): measure the gain and the added latency.
7. **Deploy:** export to ONNX, measure CPU latency, add the model version to every API response.

**Done when:** a before/after table on PlantDoc, a Grad-CAM gallery (right and wrong cases), a reliability diagram before and after temperature scaling, and the rejection threshold justified by a curve.
**Read:** Grad-CAM (arXiv 1610.02391). "On Calibration of Modern Neural Networks" (Guo et al., 2017, arXiv 1706.04599). MixUp (arXiv 1710.09412).

### Gate (Project 2)
- Explain domain shift using your own PlantVillage vs PlantDoc numbers.
- Write Adam's update rule from memory.
- From a blank file in 45 minutes: fine-tune a pretrained model with differential learning rates.

---

# PROJECT 3: CNN Architecture Lab (4 weeks)

**The problem, in plain words:** Your manager asks: "Which backbone should we use for a 10-class product classifier that runs on a phone?" You answer with architectures you implemented yourself, trained under the same recipe, and measured for accuracy, size and speed. Along the way you relive the history of CNNs from 2012 to today.

**Skills:** reading architecture papers · implementing from paper tables · depth and the vanishing gradient · bottlenecks · residual and dense connections · depthwise separable convolution · compound scaling · neural architecture search · FLOPs and latency measurement · quantization, pruning, distillation.
**Data:** Imagenette (a 10-class ImageNet subset, small and fast; use the 160 px version). CIFAR-100 optional.
**Fairness rule:** one training recipe for all models (same epochs, augmentation, optimizer and schedule). Write the recipe once in a config.

### Stage 1: The classics: AlexNet and VGG (1 week)
**Before you start, you must be able to:** compute the output shape and parameter count of a conv layer (P1).
**Steps:**
1. Read the AlexNet paper's architecture section. Implement it, adapting the first layers for 160 px inputs. Keep ReLU, dropout and local response normalization (LRN).
2. Experiment: LRN vs batch norm instead.
3. Implement VGG-11 and VGG-16 from the paper's configuration table as one configurable class.
4. Measure for each model: parameters, FLOPs (with `fvcore` or `thop`), training time per epoch, accuracy.
5. Show where VGG's parameters live (most are in the fully connected layers). Replace them with global average pooling and measure.

**Done when:** a results table and a parameter-breakdown chart for VGG.
**Lecture:** "AlexNet: the neural network that transformed Computer Vision" · "VGGNet".
**Read:** VGG (arXiv 1409.1556). The AlexNet paper (Krizhevsky et al., NeurIPS 2012).

### Stage 2: Going deeper: GoogLeNet and ResNet (1 week)
**Before you start, you must be able to:** explain why gradients can shrink as they pass back through many layers.
**Steps:**
1. Implement the Inception module (parallel 1×1, 3×3, 5×5 and pooling branches, with 1×1 bottlenecks). Compute by hand how much the bottleneck saves, then verify with the FLOP counter.
2. Build a small GoogLeNet with auxiliary classifiers. Train with and without them.
3. Implement ResNet-18 and ResNet-34 (basic block) and ResNet-50 (bottleneck block).
4. **The degradation experiment:** train a "plain" 34-layer network (same as ResNet-34 without skip connections) and ResNet-34. Log the **gradient norm per layer** during training. Plot it: the plain network's early layers barely learn. Plot training error too: the deeper plain network trains *worse*, not only tests worse.
5. Write one page: why the identity shortcut makes optimization easier.

**Done when:** the gradient-norm plot and training-error plot for plain vs residual, and all models in the results table.
**Lecture:** "GoogleNet (aka Inception V1)" · "ResNet Explained: Vanishing Gradients, Skip Connections".
**Read:** GoogLeNet (arXiv 1409.4842). ResNet (arXiv 1512.03385).

### Stage 3: Efficiency: DenseNet, SqueezeNet, MobileNet, EfficientNet (1 week)
**Before you start, you must be able to:** compute FLOPs for a standard conv layer by hand.
**Steps:**
1. **DenseNet:** implement a dense block (concatenation, growth rate) and transition layers. Note the memory use during training.
2. **SqueezeNet:** implement the fire module (squeeze 1×1, expand 1×1 and 3×3).
3. **MobileNetV1:** depthwise separable convolution. Compute the FLOP saving by hand (roughly `1/out_channels + 1/k²` of the standard cost), then verify.
4. **MobileNetV2:** inverted residuals and linear bottlenecks.
5. **EfficientNet:** read the compound scaling rule. Use `timm` for B0, and scale it yourself to a "B1-like" network by the rule (depth, width, resolution). Compare against plain width-only scaling.
6. Measure every model from Stages 1–3: accuracy, parameters, FLOPs, **CPU latency** (batch 1, after warm-up, median of 100 runs), GPU throughput, peak training memory.
7. Plot accuracy against latency and mark the Pareto front.

**Done when:** the master table and the Pareto plot. Your answer to the manager's question, in one paragraph.
**Lecture:** "The Story of SqueezeNet" · "MobileNet: Deep Learning that fits in your pocket" · "DenseNet and EfficientNet".
**Read:** DenseNet (arXiv 1608.06993). SqueezeNet (arXiv 1602.07360). MobileNet (arXiv 1704.04861). MobileNetV2 (arXiv 1801.04381). EfficientNet (arXiv 1905.11946).

### Stage 4: Search and deploy (1 week)
**Before you start, you must be able to:** read your Pareto plot and say which constraint (latency or accuracy) is binding.
**Steps:**
1. **NAS at small scale:** define a search space (number of blocks, width, kernel size 3 or 5, expansion ratio). Sample 30 candidates, train each for a few epochs, pick the best. Then try a simple evolutionary search (mutate the best, keep the top). Compare with MobileNetV2. Write how this relates to NASNet, which used reinforcement learning and very large compute for the same idea.
2. **Knowledge distillation:** train your best small network with a ResNet-50 teacher (soft targets with temperature). Measure the gain.
3. **Pruning:** magnitude pruning at 30%, 50%, 70% with fine-tuning; accuracy and real latency after each (unstructured pruning often does not speed things up; check it).
4. **Quantization:** export to ONNX and apply int8 post-training quantization. Measure accuracy and CPU latency.
5. Deploy the final model in the P2 API pattern.
6. **Write the history:** "CNNs from 2012 to today" in your own words, using *your* numbers. End with where ConvNeXt and Vision Transformers fit (a bridge to P6).

**Done when:** a search report, a compression table (distill, prune, quantize), and the history write-up.
**Lecture:** "Use Neural Network to find a good CNN Architecture: NASNet" · "A Historical Journey through CNNs and Modern Computer Vision 2010–2025".
**Read:** NASNet (arXiv 1707.07012). "Distilling the Knowledge in a Neural Network" (Hinton et al., arXiv 1503.02531).

### Gate (Project 3)
- Draw a ResNet bottleneck block and an inverted residual block from memory, with shapes.
- Compute the FLOP saving of a depthwise separable conv for given sizes.
- From a blank file in 30 minutes: a ResNet basic block with a projection shortcut.

---

# PROJECT 4: Traffic Analytics: Detect, Track, Count (4 weeks)

**The problem, in plain words:** A city wants vehicle counts per lane and direction from a fixed road camera, plus alerts for wrong-way driving. You start with classical OpenCV, move to a deep detector with tracking, then train on your own local classes (rickshaws, motorbikes, buses as they look on your roads), then make it run in real time.

**Skills:** OpenCV video processing · background subtraction · contours · IoU and NMS · Kalman filter · Hungarian matching · multi-object tracking metrics · data labeling and annotation quality · fine-tuning a detector · active learning · real-time pipelines · optimization for inference.
**Data:** traffic videos you record yourself (from a safe, legal spot) or public traffic datasets such as UA-DETRAC; MOT17 for tracking evaluation. Check the licenses.
**License note:** the Ultralytics YOLO code is AGPL-3.0. That is fine for learning. For a closed commercial product you need their commercial license or an Apache-licensed detector (for example YOLOX or an RT-DETR implementation).

### Stage 1: Classical OpenCV pipeline (4–5 days)
**Before you start, you must be able to:** read and write video frames with OpenCV and apply a filter (P1).
**Steps:**
1. Hand-count vehicles crossing a line in a 5-minute clip. This is your ground truth.
2. Background subtraction with MOG2. Clean the mask with morphology (opening, closing, dilation).
3. Find contours, filter by area and aspect ratio, compute centroids.
4. Write a simple **centroid tracker** (match nearest centroid between frames).
5. Count line crossings with direction.
6. Measure count error against your hand count. Test on a shadowy clip, a crowded clip and a night clip. Write down each failure mode.

**Done when:** counting works on the easy clip, and you have a written table of failure modes with error numbers.
**Lecture:** "Hands on Computer Vision Bootcamp | Day 1".

### Stage 2: Deep detection plus tracking (1 week)
**Before you start, you must be able to:** explain IoU and why overlapping boxes need suppression.
**Steps:**
1. Run a pretrained YOLO on your clips. Inspect the raw outputs: boxes, confidences, classes.
2. **Implement IoU and NMS yourself** (vectorized). Check against `torchvision.ops.nms`.
3. **Implement SORT yourself:** a Kalman filter with a constant-velocity model for each track (predict, then update), IoU cost matrix, Hungarian matching (`scipy.optimize.linear_sum_assignment`), track birth and death rules.
4. Swap in **ByteTrack** (which also uses low-confidence detections in a second matching round). Compare ID switches.
5. Count per class and direction from trajectories (not single frames).
6. **Evaluate tracking** on MOT17 with TrackEval: MOTA, IDF1, HOTA. Compare your SORT vs ByteTrack.
7. Compare the count error against Stage 1 on the same clips.

**Done when:** your NMS matches torchvision, a tracking metrics table (SORT vs ByteTrack), and count error better than Stage 1 on the hard clips.
**Lecture:** "Object tracking and Counting | OpenCV + YOLO" · "A beginners introduction to YOLO".
**Read:** SORT (arXiv 1602.00763). ByteTrack (arXiv 2110.06864).

### Stage 3: Your own data and classes (1 week)
**Before you start, you must be able to:** explain mAP@0.5 vs mAP@0.5:0.95.
**Steps:**
1. Choose classes the pretrained model handles poorly (for example auto-rickshaw, loaded truck, motorbike with several riders).
2. Extract 500–1,000 diverse frames (different times, weather, cameras). Avoid near-identical consecutive frames.
3. Write **annotation guidelines** (what counts as a box, occlusion rules, truncated vehicles). Label in Roboflow or CVAT.
4. **Label quality check:** relabel 50 images yourself a week later and measure agreement. Fix the guidelines.
5. Version the dataset (train/val/test by *video*, not by frame, so test frames are from unseen footage).
6. Fine-tune the detector. Report mAP@0.5, mAP@0.5:0.95, per-class AP and a confusion matrix.
7. **Active learning:** run the model on unlabeled frames, pick the 200 with lowest confidence, label them, retrain. Compare with labeling 200 random frames. Plot mAP gained per labeled image.

**Done when:** a versioned dataset with guidelines, per-class AP, and an active-learning vs random comparison.
**Lecture:** "Roboflow: Best way to build end-to-end computer vision pipeline".

### Stage 4: Real-time system (1 week)
**Before you start, you must be able to:** explain the difference between latency and throughput.
**Steps:**
1. Build a pipeline with separate stages: frame reader, detector, tracker and event writer, connected by bounded queues. Measure where time goes.
2. Export the detector to ONNX, then TensorRT (FP16) if you have an NVIDIA GPU. Compare FPS and accuracy.
3. Decide a frame-skipping strategy (detect every N frames, track in between) and measure the accuracy cost.
4. Support two camera streams at once.
5. Store crossing events in PostgreSQL. Build a dashboard of counts per hour, per class and per direction, plus wrong-way alerts.
6. **Speed estimation** (optional, links to P10): use a homography from four known road points to convert pixels to meters.
7. **Privacy:** blur faces and plates in anything stored or shown.

**Done when:** sustained FPS on your target hardware is documented, the dashboard runs on live video, and count error on a held-out clip is reported.

### Gate (Project 4)
- From a blank file in 20 minutes: vectorized IoU and NMS.
- Explain the Kalman predict and update steps and what the Hungarian algorithm solves.
- Explain how mAP is computed from a precision-recall curve.

---

# PROJECT 5: License Plate Recognition (3 weeks)

**The problem, in plain words:** A parking gate reads car plates. Two steps: find the plate, then read its characters. This teaches OCR, how to predict a sequence from an image without character positions (CTC), and how to make synthetic training data.

**Skills:** two-stage pipelines · perspective rectification · image preprocessing · OCR · CRNN · CTC loss and decoding · synthetic data · multi-frame fusion.
**Data:** CCPD (a large public parking dataset, research use; check its license) and **synthetic plates you generate** in your own country's format.
**Privacy:** plates are personal data in many places. Use public datasets or your own car. Do not collect plates of strangers for a public demo.

### Stage 1: Build it end to end (4–5 days)
**Before you start, you must be able to:** fine-tune a detector (P4 Stage 3).
**Steps:**
1. Fine-tune a detector to find plates. Measure AP.
2. Crop each plate and run an off-the-shelf OCR (Tesseract, EasyOCR or PaddleOCR).
3. Metrics: plate detection AP, **exact-match accuracy** (whole plate correct) and **character error rate** (CER, edit distance ÷ length). Implement CER yourself.
4. Wrap it in FastAPI: image in, plate text and confidence out.

**Done when:** a pipeline table with detection AP, exact match and CER.
**Lecture:** "YOLO + OCR for License Plate Recognition".

### Stage 2: Preprocessing and rectification (3–4 days)
**Before you start, you must be able to:** explain what a homography does (preview of P10).
**Steps:**
1. Predict or find the plate's four corners (contours, or a small keypoint head).
2. Warp the plate to a flat rectangle with a perspective transform.
3. Try contrast enhancement (CLAHE), denoising, binarization and upscaling.
4. Measure the CER change after **each** step separately. Keep only the steps that help.

**Done when:** an ablation table of preprocessing steps vs CER.

### Stage 3: Train your own recognizer (1 week)
**Before you start, you must be able to:** explain an RNN or GRU at a high level, and the chain rule through time.
**Steps:**
1. **Synthetic data generator:** render plates in your format (fonts, character set, layout), then add perspective, blur, noise, lighting, dirt and motion blur. Generate 100k.
2. Build a **CRNN**: CNN feature extractor → feature columns as a sequence → bidirectional LSTM → per-step character probabilities.
3. Train with **CTC loss** (`torch.nn.CTCLoss`). Implement greedy decoding (collapse repeats, remove blanks) yourself, then beam search.
4. Train on synthetic only, then synthetic plus 10%, 50% and 100% of the real data. Plot CER for each. This is the synthetic-to-real gap.
5. Compare with the off-the-shelf OCR from Stage 1.

**Done when:** CRNN CER beats the off-the-shelf OCR on your test set, and the synthetic-to-real plot is in the README.
**Read:** CRNN (arXiv 1507.05717). Graves et al., "Connectionist Temporal Classification" (ICML 2006).

### Stage 4: Video and production (3–4 days)
**Before you start, you must be able to:** run tracking on video (P4 Stage 2).
**Steps:**
1. Track plates across frames and combine the readings (character voting weighted by confidence).
2. Validate results against your plate format with a regex; low-confidence reads go to a "needs review" queue.
3. Build a test set for hard conditions (night, rain, blur, angle) and report CER per condition.
4. Edge deployment: ONNX, latency on CPU.
5. Write a data-retention policy for the system (how long plate reads are kept, who can access them).

**Done when:** multi-frame fusion beats single-frame reading, and per-condition results are reported.

### Gate (Project 5)
- Explain CTC: the blank symbol, collapsing, and why no character-position labels are needed.
- Implement CER and greedy CTC decoding from memory.

---

# PROJECT 6: Vision Transformers from Scratch: ViT, DeiT, Swin (4–5 weeks)

**The problem, in plain words:** A CNN looks at small neighborhoods. A transformer lets every image patch look at every other patch. You build attention by hand, then ViT, DeiT and Swin, and you find out when transformers beat CNNs and when they don't.

**Skills:** self-attention · Q, K, V · scaled dot product · causal masks · multi-head attention with tensors · parameter counting · patch embedding · positional embeddings · inductive bias · strong augmentation · distillation · window attention · hierarchical features.
**Data:** CIFAR-10, then Imagenette.

### Stage 1: Attention mechanics (1 week)
**Before you start, you must be able to:** do batched matrix multiplication with shapes in your head (`B×N×D @ B×D×N`).
**Steps:**
1. **Simplified self-attention** with no weights: attention scores as dot products of the input vectors, softmax, weighted sum. Print the attention matrix for 4 toy tokens.
2. **Trainable Q, K, V** projections. Scale by `1/√d`. Show with random vectors why the softmax saturates without the scaling.
3. **Causal mask:** prevent attending to future positions. Test that changing a future token does not change earlier outputs.
4. **Multi-head attention:** first with a Python loop over heads, then fully **vectorized** with reshapes (or `einsum`). Check both against `torch.nn.MultiheadAttention` and `F.scaled_dot_product_attention`.
5. Build one full transformer block (attention, MLP, layer norm, residuals). Count its parameters by hand and with code.
6. **Count GPT-3's parameters by hand** (96 layers, model width 12,288, plus embeddings) and check that you get about 175 billion.
7. If you have not done Project D-3 in the AI roadmap (mini-GPT), train a tiny character-level model for 20 minutes to see attention learn something.

**Done when:** your attention matches PyTorch's within tolerance, the causal test passes, and your parameter counts are correct.
**Lecture:** the "Transformers for Vision" series: "How transformer took over computer vision?", "The journey of a single token", "From RNNs to Transformers", "Introduction to self attention", "Q, K, V intuition", "Understanding causal attention", "Introduction to Multi head attention", "Implementing multi head attention with tensors", "Let us hand-calculate how GPT-3 has 175B parameters".
**Read:** "Attention Is All You Need" (arXiv 1706.03762). Raschka, *Build a Large Language Model (From Scratch)*, the attention chapter.

### Stage 2: ViT from scratch (1 week)
**Before you start, you must be able to:** write multi-head attention from a blank file (Stage 1).
**Steps:**
1. **Patch embedding** as a conv with kernel = stride = patch size. Check the shapes.
2. Add a CLS token and learned positional embeddings. Stack encoder blocks. Add an MLP head.
3. Train a small ViT from scratch on CIFAR-10 with your P2 recipe. Compare with your ResNet-18 from P3. Expect the ViT to be clearly worse.
4. Close the gap: RandAugment, MixUp and CutMix, label smoothing, warmup plus cosine schedule, longer training. Record each gain.
5. Write half a page: why ViT needs more data or augmentation (CNNs have built-in locality and translation equivariance; ViT must learn them).
6. Visualize: attention maps from the CLS token (attention rollout), and the similarity between positional embeddings (they learn a 2D grid).
7. Fine-tune a **pretrained** ViT from `timm` on the same data. Compare with your scratch model.

**Done when:** a table (scratch ViT, ViT with strong augmentation, pretrained ViT, ResNet-18), attention-map and positional-embedding figures.
**Lecture:** "Introduction to Vision Transformer (ViT)" · "Coding a Vision Transformer from scratch using PyTorch" · "Build Vision Transformer ViT From Scratch" · "Vision Transformer paper dissection".
**Read:** ViT (arXiv 2010.11929).

### Stage 3: DeiT: data-efficient training (1 week)
**Before you start, you must be able to:** explain knowledge distillation (P3 Stage 4).
**Steps:**
1. Add a **distillation token** to your ViT alongside the CLS token.
2. Use your best CNN (from P3) as the teacher. Implement hard distillation (teacher's predicted label) and soft distillation (KL divergence with temperature).
3. Compare: ViT, DeiT soft, DeiT hard, at the same training budget.
4. Data efficiency: train with 10%, 25% and 100% of the data. Which model degrades least?
5. Check whether the CLS and distillation token outputs agree, and what happens if you average them at inference.

**Done when:** a comparison table and the data-efficiency plot.
**Lecture:** "Coding DeiT Data Efficient Image Transformer from scratch" · "Dissecting DeiT paper".
**Read:** DeiT (arXiv 2012.12877).

### Stage 4: Swin Transformer (1–1.5 weeks)
**Before you start, you must be able to:** explain why global attention costs grow with the square of the number of patches.
**Steps:**
1. Implement patch partition and **window attention** (attention only inside fixed windows).
2. Implement **shifted windows** with a cyclic shift and the attention mask so that shifted windows do not mix unrelated regions. Test the mask on a tiny grid where you can check by hand.
3. Add **relative position bias** and **patch merging** (downsampling between stages) for a 4-stage hierarchy.
4. Train a small Swin on Imagenette. Compare ViT, DeiT, Swin and ResNet on accuracy, FLOPs and **memory as image size grows** (224, 384, 512). Plot it: quadratic for ViT, close to linear for Swin.
5. Extract Swin's multi-scale feature maps and explain why they suit detection and segmentation (bridge to P7 and P8).
6. Write three-pass reading notes for the ViT, DeiT and Swin papers: summary, method, and what you would test next.

**Done when:** the shifted-window mask test passes, a comparison table, and the memory-vs-resolution plot.
**Lecture:** "Introduction to Swin transformer" · "Swin transformer paper dissection" · "Coding Swin transformer from scratch".
**Read:** Swin (arXiv 2103.14030).

### Gate (Project 6)
- From a blank file in 1 hour: multi-head attention plus ViT patch embedding, with shape checks.
- Explain the shifted-window attention mask with a drawing.
- Explain, with your numbers, why ViT needs more data than a CNN.

---

# PROJECT 7: Object Detection Internals: R-CNN → Faster R-CNN → YOLO → DETR (5 weeks)

**The problem, in plain words:** In P4 you used a detector as a black box. Now you open it. You rebuild the history of detection on Pascal VOC and understand exactly what proposals, anchors, region pooling, one-stage heads and set prediction do.

**Skills:** region proposals · bounding-box regression · RoI Pool and RoI Align · anchors · region proposal networks · feature pyramids · one-stage detection loss · focal loss · Hungarian matching · set prediction loss · writing your own mAP.
**Data:** Pascal VOC 2007 and 2012 (20 classes).

### Stage 1: The two-stage idea: R-CNN and Fast R-CNN (1 week)
**Before you start, you must be able to:** implement IoU and NMS (P4 gate) and fine-tune a classifier (P2).
**Steps:**
1. Generate proposals with selective search (OpenCV contrib module) for 200 images. Measure proposal recall (what share of ground-truth boxes have a proposal with IoU ≥ 0.5).
2. **R-CNN-lite:** crop and warp each proposal, classify with a pretrained CNN fine-tuned on VOC crops, add a bounding-box regression head, apply NMS. Measure accuracy and seconds per image (it will be slow).
3. **Fast R-CNN idea:** run the CNN once per image and pool each proposal from the shared feature map. Implement **RoI Pool** and **RoI Align** yourself. Check against `torchvision.ops`. Show the misalignment RoI Pool causes on small objects.
4. Compare the speed of the two approaches.

**Done when:** a working R-CNN-lite with measured speed, and your RoI Align matching torchvision.
**Lecture:** "Object Detection using R-CNN, Fast R-CNN, and Faster R-CNN".
**Read:** R-CNN (arXiv 1311.2524). Fast R-CNN (arXiv 1504.08083).

### Stage 2: Faster R-CNN dissected (1–1.5 weeks)
**Before you start, you must be able to:** explain how a box is encoded as offsets relative to another box.
**Steps:**
1. **Write your own VOC mAP evaluation** first. Check it against `torchmetrics` or `pycocotools` on the same predictions.
2. Fine-tune torchvision's Faster R-CNN with an FPN on VOC. Record mAP.
3. Implement these parts yourself and test each against torchvision's: anchor generation (scales and aspect ratios per level), box encoding and decoding (deltas), positive/negative anchor sampling.
4. Visualize: anchors on an image, the RPN's top proposals, and final detections.
5. Experiment: anchor sizes and ratios; with vs without FPN; AP for small, medium and large objects.

**Done when:** your mAP matches the library, your anchor and box-coding functions pass tests, and the FPN ablation is reported.
**Read:** Faster R-CNN (arXiv 1506.01497). FPN (arXiv 1612.03144).

### Stage 3: One-stage detection: YOLO from scratch (1–1.5 weeks)
**Before you start, you must be able to:** explain the difference between two-stage and one-stage detectors.
**Steps:**
1. Build a **YOLOv1-style** detector: pretrained backbone, S×S grid, each cell predicting boxes, objectness and class probabilities.
2. Write the loss yourself (coordinate loss, objectness loss for cells with and without objects, class loss) with its weighting.
3. Train on VOC. Report mAP and FPS.
4. Upgrade in steps, measuring each: anchor-based multi-scale heads (YOLOv3 idea); then anchor-free center-based prediction (FCOS / YOLOX idea).
5. Add **focal loss** (RetinaNet) for the class imbalance between background and objects. Measure.
6. Compare with Faster R-CNN: mAP, FPS, small-object AP.

**Done when:** your YOLO trains to a sensible mAP, a table of each upgrade, and a one-stage vs two-stage comparison.
**Lecture:** "A beginners introduction to YOLO".
**Read:** YOLO (arXiv 1506.02640). Focal Loss / RetinaNet (arXiv 1708.02002).

### Stage 4: DETR: detection as set prediction (1–1.5 weeks)
**Before you start, you must be able to:** pass the P6 gate (transformer encoder and decoder).
**Steps:**
1. Build DETR: CNN backbone → transformer encoder → decoder with learned **object queries** → class and box heads.
2. Implement **Hungarian matching** between predictions and ground truth (cost = class probability + L1 box distance + generalized IoU) with `linear_sum_assignment`.
3. Implement the set loss (cross-entropy with a "no object" class, L1, GIoU) and the auxiliary decoding losses.
4. Train on a small VOC subset. DETR converges slowly; document how slowly and why.
5. Fine-tune a pretrained DETR (Hugging Face `transformers`) on VOC. Show that no NMS is needed and check for duplicate boxes.
6. Read about Deformable DETR and RT-DETR and write what they fix.
7. Final table: every detector from this project, with mAP, FPS, parameters, training time and small-object AP.

**Done when:** matching and loss are tested, DETR fine-tune results are in, and the final comparison table is complete.
**Lecture:** "Detection Transformer DETR intuition" · "Coding Detection Transformer (DETR)".
**Read:** DETR (arXiv 2005.12872).

### Gate (Project 7)
- From a blank file in 45 minutes: anchor generation and box encode/decode.
- Explain Hungarian matching in DETR and why DETR needs no NMS.
- Compute mAP from a list of predictions and ground truths by hand for a tiny example.

---

# PROJECT 8: Segmentation: U-Net Family → Mask R-CNN → SAM (4–5 weeks)

**The problem, in plain words:** (a) Outline polyps in colonoscopy images so a doctor can see them clearly (semantic segmentation). (b) Outline every individual cell nucleus in microscope images and count them, even when they touch (instance segmentation). (c) Use a foundation model (SAM) to segment with a click and to speed up labeling. This is a learning project, not a medical device.

**Skills:** pixel-wise prediction · encoder–decoder with skips · joint image/mask augmentation · Dice and IoU · segmentation losses · attention gates · nested skips · instance vs semantic segmentation · RoI Align mask head · watershed · promptable foundation models · annotation speed.
**Data:** Kvasir-SEG (about 1,000 polyp images with masks). The 2018 Data Science Bowl nuclei dataset (Kaggle). Check both licenses.

### Stage 1: U-Net end to end (1 week)
**Before you start, you must be able to:** explain transposed convolution vs upsampling followed by convolution.
**Steps:**
1. Load images and masks. Check that every mask aligns with its image (overlay 20 by eye).
2. **Joint augmentation** with albumentations: the same flip, crop and rotation applied to image and mask; color changes on the image only.
3. Build **U-Net from scratch:** encoder blocks, bottleneck, decoder with skip connections (concatenate). Try transposed conv vs bilinear upsampling plus conv.
4. Losses: BCE, Dice, and BCE + Dice. Implement Dice loss yourself.
5. Metrics: Dice and IoU **per image**, then averaged. Implement them yourself.
6. Visualize overlays of prediction vs ground truth for best and worst cases.
7. Serve `POST /segment` that returns the mask as a PNG.

**Done when:** a loss comparison table, an overlay gallery, and the endpoint working.
**Lecture:** "UNet: the 2015 model with 118k+ citations that changed segmentation".
**Read:** U-Net (arXiv 1505.04597).

### Stage 2: The U-Net family (1 week)
**Before you start, you must be able to:** write U-Net and Dice loss from a blank file.
**Steps:**
1. Implement **Residual U-Net** (residual blocks in the encoder and decoder).
2. Implement **Attention U-Net** (attention gates on skip connections). Visualize the gate maps.
3. Implement **UNet++** (nested, dense skip paths) with deep supervision.
4. Add a pretrained encoder (ResNet or EfficientNet via `segmentation_models_pytorch`).
5. Compare all variants: Dice, IoU, boundary quality (boundary F1 or Hausdorff distance), results on small polyps only, parameters and speed.
6. Post-processing: threshold choice from validation, removing tiny blobs with morphology. Measure the effect.

**Done when:** a comparison table, including small-polyp results, and gate-map visualizations.
**Lecture:** "UNet and its Family: UNet++, Residual UNet, and Attention UNet".
**Read:** UNet++ (arXiv 1807.10165). Attention U-Net (arXiv 1804.03999).

### Stage 3: Instance segmentation (1 week)
**Before you start, you must be able to:** explain RoI Align (P7 Stage 1).
**Steps:**
1. Write down why semantic segmentation cannot count touching nuclei.
2. Fine-tune torchvision's **Mask R-CNN** on the nuclei data. Look at how the mask head works on RoI-aligned features.
3. Alternative pipeline: U-Net predicting the foreground plus the distance transform, then **watershed** to split touching nuclei.
4. Evaluate both with instance metrics (AP at several IoU thresholds, count accuracy per image).
5. Failure gallery: clumped nuclei, faint nuclei, different stain colors.

**Done when:** Mask R-CNN vs U-Net + watershed comparison with instance metrics.
**Lecture:** "Introduction to Mask R-CNN for image segmentation".
**Read:** Mask R-CNN (arXiv 1703.06870).

### Stage 4: Segment Anything (1 week)
**Before you start, you must be able to:** pass the P6 gate (ViT).
**Steps:**
1. Run SAM zero-shot on Kvasir-SEG with point prompts and with box prompts. Compare Dice against your trained models.
2. Build a **detector → box → SAM mask** pipeline (any trained detector plus SAM).
3. Fine-tune only SAM's **mask decoder** on Kvasir (freeze the heavy image encoder). Measure the gain.
4. **Annotation speed study:** label 30 images by drawing polygons, and 30 with SAM-assisted clicking. Record the minutes and the mask quality of each.
5. Optional: SAM 2 on a short video for tracking a mask over time.
6. Write how SAM's three parts (image encoder, prompt encoder, mask decoder) split the work, and why the image embedding is computed only once per image.

**Done when:** zero-shot vs fine-tuned vs your U-Net table, and the annotation-time comparison.
**Lecture:** "Segment Anything Model (SAM): An introduction" · "Transformers for Detection and Segmentation: DETR and SAM from scratch" (compilation).
**Read:** Segment Anything (arXiv 2304.02643).

### Gate (Project 8)
- From a blank file in 1 hour: U-Net plus Dice loss plus per-image Dice metric.
- Explain why watershed or Mask R-CNN is needed to count touching objects.
- Explain SAM's encoder / prompt encoder / decoder roles.

---

# PROJECT 9: Video Understanding: Fall Detection and Action Recognition (4 weeks)

**The problem, in plain words:** Detect when an elderly person falls at home and send an alert, with very few false alarms (sitting down fast or lying on a bed must not trigger it). Then recognize general actions in video. The design keeps privacy: video stays on the device and only body keypoints are processed and stored.

**Skills:** pose estimation · event-level metrics · sliding windows · temporal models (1D CNN, GRU, temporal transformer) · leakage across subjects · optical flow · 3D CNNs · space-time attention · real-time alerting.
**Data:** public fall datasets such as UR Fall Detection and Le2i (check licenses); a UCF101 subset for action recognition; your own recorded clips of normal activities (sitting, lying down, bending) to test false alarms.

### Stage 1: Build it end to end (1 week)
**Before you start, you must be able to:** run a pretrained model on video frames (P4).
**Steps:**
1. Run a pretrained pose estimator (for example a keypoint model from torchvision or MediaPipe) on every frame.
2. Write rules: the hip's vertical speed, the body's angle from vertical, and how long the person stays on the ground.
3. Define **event-level metrics:** fall recall (falls detected) and **false alarms per hour** on your normal-activity clips. Implement them.
4. Streamlit demo: a video in, the skeleton overlay and a fall alert out.

**Done when:** recall and false alarms per hour are measured for the rule system.
**Lecture:** "Build and deploy Computer Vision Model for fall detection | Roboflow + Streamlit".

### Stage 2: Temporal models on keypoints (1 week)
**Before you start, you must be able to:** explain why a single frame cannot tell a fall from lying down.
**Steps:**
1. Turn keypoint sequences into sliding windows (for example 2 seconds) with labels.
2. **Split by person**, not by clip. The same person in train and test inflates results; show it by also running a random split.
3. Train a 1D CNN, a GRU and a small temporal transformer on the windows.
4. Handle class imbalance (falls are rare): weighted loss or sampling.
5. Compare with the rules on recall and false alarms per hour.

**Done when:** a comparison table, plus the random-split vs per-person-split numbers.

### Stage 3: Video models on pixels (1 week)
**Before you start, you must be able to:** pass the P6 gate.
**Steps:**
1. Compute dense **optical flow** (Farneback) and visualize it. Write the two-stream idea (appearance plus motion).
2. Fine-tune a pretrained **3D CNN** (R(2+1)D from torchvision) on a UCF101 subset (for example 10 classes).
3. Implement **TimeSformer-lite:** patch tokens over several frames, then compare joint space-time attention with **divided** attention (time attention, then space attention). Measure memory and speed at 8 and 16 frames.
4. Fine-tune a pretrained video transformer (TimeSformer or VideoMAE from Hugging Face) on the same subset.
5. Table: accuracy, FLOPs, memory, training time for each model. Note the effect of how you sample frames.

**Done when:** the video-model comparison table, including the joint vs divided attention cost measurement.
**Lecture:** "TimeSformer from scratch: How to use Vision Transformer (ViT) for videos?".
**Read:** TimeSformer (arXiv 2102.05095).

### Stage 4: Deployment (1 week)
**Before you start, you must be able to:** explain the trade-off between recall and false alarms.
**Steps:**
1. Run the best fall model in real time on a webcam or video stream.
2. Add **hysteresis** (alert only after N positive windows; a cool-down after each alert) and measure its effect.
3. Choose the threshold for a target false-alarm rate (for example under 1 per day) and report the recall you get.
4. Alerts by message or email through a simple service.
5. Measure latency and resource use on a laptop CPU or a small edge device.
6. Hard-case test set: occlusion by furniture, a pet, darkness, two people. Report results per case.
7. Write the privacy design: what is processed, what is stored, who can see it.

**Done when:** recall at a fixed false-alarm rate, latency on the target device, and the hard-case table.

### Gate (Project 9)
- Explain why divided space-time attention is cheaper than joint attention, with the complexity.
- Explain why the split must be by person.

---

# PROJECT 10: Geometry and 3D Vision (4 weeks)

*Not in your playlist, but a core part of computer vision. Robotics, AR, mapping and measurement jobs require it.*

**The problem, in plain words:** Stitch photos into a panorama, measure real distances from a photo, estimate depth, and reconstruct an object in 3D from ordinary phone photos.

**Skills:** keypoints and descriptors · matching · RANSAC · homography · camera model · calibration · pose estimation (PnP) · epipolar geometry · stereo · monocular depth · structure from motion · bundle adjustment · NeRF and Gaussian splatting.
**Data:** your own phone photos and a printed checkerboard.

### Stage 1: Features and homography (1 week)
**Before you start, you must be able to:** apply image filters and compute gradients (P1).
**Steps:**
1. Implement the **Harris corner** detector. Compare with OpenCV's.
2. Use SIFT and ORB to detect and describe keypoints. Match with Lowe's ratio test.
3. Implement homography estimation with the **DLT** method, then wrap it in **RANSAC** yourself. Compare with `cv2.findHomography`.
4. Stitch 3–5 photos into a panorama with blending.
5. Build a document scanner (page detection, perspective warp). DocLens reuses this in P15.

**Done when:** your RANSAC homography matches OpenCV's, and a panorama and a scanned document are in the README.
**Read:** Szeliski, *Computer Vision: Algorithms and Applications* (free: https://szeliski.org/Book/), the chapters on feature detection and image alignment.

### Stage 2: Camera model and calibration (1 week)
**Before you start, you must be able to:** multiply 3×4 and 3×3 matrices and explain homogeneous coordinates.
**Steps:**
1. Write down the pinhole model: intrinsics, extrinsics, lens distortion.
2. **Calibrate your phone camera** with a checkerboard (20+ photos at different angles). Report reprojection error. Undistort an image.
3. Use `solvePnP` with a printed marker to draw a 3D cube on it in live video (simple AR).
4. Measure real distances on a flat surface from one photo using a homography and a known reference size. Check against a tape measure.
5. Optional: add speed estimation to P4 using a road-plane homography.

**Done when:** reprojection error is reported, the AR cube is stable, and measured distances are compared with the tape measure.

### Stage 3: Depth (1 week)
**Before you start, you must be able to:** explain the epipolar constraint in one sentence.
**Steps:**
1. Take a stereo pair (two photos with a small sideways shift), compute the fundamental matrix, rectify the pair.
2. Compute disparity with block matching and with SGBM. Convert disparity to depth using your calibration.
3. Run a monocular depth model (for example Depth Anything). Compare relative vs metric depth with your stereo result.
4. Build a point cloud and view it with Open3D.

**Done when:** a stereo depth map, a monocular depth map, a comparison, and a point cloud screenshot.
**Read:** Depth Anything (arXiv 2401.10891). Szeliski, the stereo chapter.

### Stage 4: 3D reconstruction (1 week)
**Before you start, you must be able to:** explain triangulation from two views.
**Steps:**
1. Take 50–100 photos around an object. Run **COLMAP** structure from motion. Inspect each stage: feature extraction, matching, incremental reconstruction, bundle adjustment.
2. Train a NeRF or a **Gaussian splatting** model (for example with `nerfstudio`) on the same photos.
3. Hold out 10% of the photos and report PSNR on them.
4. Write one page: how visual SLAM differs from offline structure from motion.

**Done when:** a reconstructed 3D model and held-out-view PSNR are reported.
**Read:** NeRF (arXiv 2003.08934). 3D Gaussian Splatting (arXiv 2308.04079). Szeliski, the structure-from-motion chapter.

### Gate (Project 10)
- Derive the DLT equations for a homography.
- Explain the epipolar constraint and what the fundamental matrix encodes.
- Calibrate a camera from memory (steps and what each output means).

---

# PROJECT 11: Generative Vision: Autoencoder → VAE → Diffusion (5 weeks)

**The problem, in plain words:** (a) A factory wants to detect defective parts, but has almost no photos of defects, only of good parts. Learn what "normal" looks like and flag what is different. (b) Generate new images: first blurry ones with a VAE, then sharp ones with diffusion, then controlled ones.

**Skills:** reconstruction-based anomaly detection · AUROC · bottlenecks · reparameterization trick · ELBO · latent spaces · noise schedules · time-conditioned U-Nets · DDPM training and sampling · DDIM · FID · classifier-free guidance · latent diffusion · LoRA fine-tuning of a diffusion model.
**Data:** MVTec AD (industrial anomaly detection, 15 categories; research license). Fashion-MNIST and Oxford Flowers 102 at 32–64 px for generation.
**Responsible use:** do not generate images of real people.

### Stage 1: Autoencoders for anomaly detection (1 week)
**Before you start, you must be able to:** pass the P1 gate and explain what a bottleneck is.
**Steps:**
1. Train a convolutional autoencoder on **good** images of one MVTec category (for example "bottle").
2. Anomaly score = reconstruction error. Make pixel-level error heatmaps.
3. Compute image-level and pixel-level **AUROC** on the test set (which has defects).
4. Ablate the bottleneck size. Too large and it reconstructs defects too; show it.
5. Train a **denoising autoencoder** and compare.
6. Compare with a **feature-based method** (PatchCore-lite: features from a pretrained CNN, then nearest-neighbor distance to good patches). It usually wins by a lot. Write down why reconstruction is not always the best tool.

**Done when:** an AUROC table (AE, denoising AE, feature-based) and heatmap figures.
**Lecture:** "Autoencoder from scratch in 60 minutes".

### Stage 2: Variational autoencoder (1 week)
**Before you start, you must be able to:** explain KL divergence between two Gaussians.
**Steps:**
1. Derive the **ELBO** on paper: reconstruction term minus KL term.
2. Implement a VAE with the **reparameterization trick**. Explain why sampling would otherwise block gradients.
3. Train on Fashion-MNIST, then Flowers at 64 px.
4. Sample new images; interpolate between two images in latent space; plot a 2D latent space colored by class (Fashion-MNIST).
5. Try **beta-VAE** (weight on KL) at several values. Show the trade-off between sharpness and a smooth latent space.
6. Write why VAE samples look blurry.

**Done when:** samples, interpolations, latent plot and a beta comparison.
**Lecture:** "Variational Autoencoder [VAE] from scratch".
**Read:** VAE (arXiv 1312.6114). Prince, the VAE chapter.

### Stage 3: DDPM from scratch (1.5 weeks)
**Before you start, you must be able to:** write a U-Net from a blank file (P8 gate).
**Steps:**
1. Implement the **forward process**: noise schedule (linear and cosine), closed-form `q(x_t | x_0)`. Visualize an image at increasing noise levels.
2. Build the denoising network: your P8 U-Net plus **sinusoidal time embeddings** injected into each block, plus self-attention at low resolution.
3. Training: pick a random t, add noise, predict the noise, MSE loss.
4. **Sampling:** the reverse loop from pure noise. Save intermediate steps as a strip.
5. Train on Flowers at 32–64 px. Measure **FID** (`torchmetrics` or `clean-fid`) against real images.
6. Implement **DDIM** sampling. Plot FID against the number of sampling steps (1000, 250, 50, 20).
7. Compare linear and cosine schedules.

**Done when:** generated samples, the denoising strip, FID for both schedules, and the steps-vs-FID plot.
**Lecture:** "Diffusion model (DDPM) PART 1: theory and intuition" · "Diffusion model (DDPM) PART 2: Coding from scratch".
**Read:** DDPM (arXiv 2006.11239). DDIM (arXiv 2010.02502). Prince, the diffusion chapter.

### Stage 4: Control and latent diffusion (1.5 weeks)
**Before you start, you must be able to:** write the DDPM training step and sampling step from memory.
**Steps:**
1. **Class-conditional diffusion** with **classifier-free guidance** (randomly drop the label during training; combine conditional and unconditional predictions at sampling). Plot FID and diversity against the guidance scale.
2. **Latent diffusion:** use your Stage 2 VAE (or a pretrained image autoencoder) to compress images, train diffusion in the latent space, decode. Compare training speed and quality with pixel-space diffusion.
3. With the `diffusers` library, run a pretrained text-to-image model, then fine-tune it with LoRA on 10–20 photos of an object you own. Evaluate before vs after on 20 prompts.
4. Write how the pieces connect: VAE (compression), U-Net (denoiser), text encoder (conditioning), guidance (control).

**Done when:** the guidance-scale plot, latent vs pixel comparison, and LoRA before/after samples.
**Read:** Classifier-Free Diffusion Guidance (arXiv 2207.12598). Latent Diffusion Models (arXiv 2112.10752).

### Gate (Project 11)
- Derive the VAE ELBO.
- From memory: the DDPM training step and sampling step.
- Explain why feature-based anomaly detection often beats reconstruction.

---

# PROJECT 12: Self-Supervised Learning: SimCLR → MAE → JEPA (4 weeks)

**The problem, in plain words:** Labels are expensive. You have 100,000 unlabeled images and only a few thousand labeled. Can a model learn useful features from the unlabeled images alone? This is how modern vision backbones are trained.

**Skills:** contrastive learning · augmentation as supervision · NT-Xent loss · representation collapse · linear probe and kNN evaluation · masked image modeling · predicting in representation space · EMA target encoders · label efficiency.
**Data:** STL-10 (100k unlabeled images plus 5k labeled, 10 classes).

### Stage 1: Supervised baseline and SimCLR (1 week)
**Before you start, you must be able to:** pass the P3 gate.
**Steps:**
1. Supervised baselines with 1%, 10% and 100% of the labels. This is what SSL must beat.
2. Build the SimCLR augmentation pipeline (two random views per image: crop, color jitter, blur, grayscale).
3. Encoder (ResNet-18) plus projection head. Implement the **NT-Xent loss** yourself.
4. Pretrain on the unlabeled images. Evaluate with a **linear probe** and **kNN** on the labeled set.
5. Ablate: remove color jitter, then remove cropping. Watch quality fall. Show what happens with a tiny batch size.

**Done when:** linear probe and kNN results vs the supervised baselines, and the augmentation ablation.
**Lecture:** "Contrastive learning for Vision Language Models" (the contrastive loss part).
**Read:** SimCLR (arXiv 2002.05709).

### Stage 2: Masked autoencoders (1 week)
**Before you start, you must be able to:** pass the P6 gate.
**Steps:**
1. Use your ViT encoder from P6. Mask 75% of patches at random; the encoder sees only visible patches.
2. A lightweight decoder reconstructs the pixels of the masked patches; the loss is only on masked patches.
3. Pretrain on unlabeled STL-10. Evaluate with linear probe and full fine-tuning.
4. Ablate the masking ratio (25%, 50%, 75%, 90%).
5. Show reconstructions of masked images.

**Done when:** MAE results vs SimCLR, and the masking-ratio plot.
**Read:** MAE (arXiv 2111.06377).

### Stage 3: JEPA: predicting representations, not pixels (1 week)
**Before you start, you must be able to:** explain why reconstructing pixels may waste capacity on unimportant detail.
**Steps:**
1. Read the I-JEPA paper three times (summary, method, details).
2. Build I-JEPA-lite: a context encoder sees part of the image; a **target encoder** (an exponential moving average of the context encoder) encodes masked target blocks; a predictor predicts the target embeddings from the context.
3. Train on STL-10. Watch for **collapse** (all embeddings the same). Log the standard deviation of embeddings to detect it.
4. Compare with MAE and SimCLR on linear probe and kNN.
5. Optional: DINO-style self-distillation as a fourth method.

**Done when:** a three-way (or four-way) comparison table and a collapse-monitoring plot.
**Lecture:** "Reading JEPA paper (Yann LeCun co-author)".
**Read:** I-JEPA (arXiv 2301.08243). DINO (arXiv 2104.14294).

### Stage 4: Transfer and label efficiency (1 week)
**Before you start, you must be able to:** explain linear probing vs fine-tuning.
**Steps:**
1. Transfer each pretrained encoder to plant disease (P2) with 1% and 10% of its labels.
2. Transfer to segmentation (P8) as the U-Net encoder.
3. Table: method × task × label fraction.
4. Write a one-page guide: "Which self-supervised method should I use, and when?"

**Done when:** the transfer table and the guide.

### Gate (Project 12)
- Write NT-Xent loss from memory.
- Explain why MAE masks so much, and why JEPA uses an EMA target encoder.

---

# PROJECT 13: Visual Search and Metric Learning (3 weeks)

**The problem, in plain words:** A shopper uploads a photo and gets the same or similar products. The model must work on products it never saw in training. This is direct preparation for multimodal retrieval (MM-08).

**Skills:** embeddings · cosine similarity · open-set evaluation · contrastive and triplet loss · hard-negative mining · margin-based losses (ArcFace) · vector indexes · recall vs latency vs memory · near-duplicate detection.
**Data:** Stanford Online Products (about 120k images of about 22k products; the standard split tests on products not seen in training).

### Stage 1: Baseline retrieval (4–5 days)
**Before you start, you must be able to:** pass the P3 gate.
**Steps:**
1. Embed all images with a pretrained CNN and a pretrained ViT. Normalize the embeddings.
2. Exact nearest-neighbor search by cosine similarity. Then build a FAISS flat index.
3. Metrics: **Recall@1, @10, @100** and mAP@R. Implement Recall@K yourself.
4. API: upload a photo, return the top 10 products.

**Done when:** baseline Recall@K for both backbones and a working search endpoint.

### Stage 2: Metric learning (1 week)
**Before you start, you must be able to:** explain why classification training may not produce good embeddings for unseen classes.
**Steps:**
1. Train with contrastive loss, then **triplet loss** with batch-hard and semi-hard mining (implement the mining).
2. Train with a margin-based classification loss (ArcFace) and with a proxy-based loss.
3. **Open-set evaluation:** train on training products, test on unseen products.
4. Compare all losses with the pretrained baseline. Visualize the embedding space (UMAP) for 20 test products.

**Done when:** a loss comparison table on unseen classes and the embedding visualization.
**Read:** ArcFace (arXiv 1801.07698). "In Defense of the Triplet Loss for Person Re-Identification" (arXiv 1703.07737), for batch-hard mining.

### Stage 3: Search at scale (4–5 days)
**Before you start, you must be able to:** explain why exact search does not scale to billions of vectors.
**Steps:**
1. Add distractor vectors to reach about 1 million.
2. Compare FAISS indexes: flat, IVF, HNSW, IVF-PQ. Plot recall against latency and memory.
3. Re-ranking: query expansion, or exact re-scoring of the top 100.
4. Near-duplicate detection: perceptual hashing vs embedding similarity. Measure precision on 200 labeled pairs.

**Done when:** the recall–latency–memory plot and a recommendation for which index to use when.
**Read:** HNSW (arXiv 1603.09320). FAISS (https://github.com/facebookresearch/faiss).

### Stage 4: Text-to-image search (4–5 days)
**Before you start, you must be able to:** explain a symmetric contrastive loss between two modalities.
**Steps:**
1. Use pretrained CLIP for text → product image search with product titles as queries. Measure Recall@K.
2. Fine-tune CLIP on product image–title pairs. Compare before and after.
3. Hybrid search: combine image–image and text–image scores. Measure.
4. Write how this pipeline carries over to DocLens page search (MM-C in the AI roadmap).

**Done when:** text-to-image Recall@K before and after fine-tuning, and the hybrid result.

### Gate (Project 13)
- From memory: triplet loss with batch-hard mining, and Recall@K.
- Explain the trade-offs between flat, IVF, HNSW and PQ indexes.

---

# PROJECT 14: Vision-Language Models: CLIP → NanoVLM → LLaVA-style (5–6 weeks)

**The problem, in plain words:** Let a user ask questions about an image, like "What disease does this leaf have, and what in the image shows it?" You train a small CLIP, build a small VLM by connecting a vision encoder to a language model, instruction-tune it, and compare the main ways VLMs fuse images and text.

**Skills:** contrastive image–text pretraining · zero-shot classification · visual tokens · projection layers · captioning · instruction tuning · LoRA · VQA evaluation · hallucination measurement · single-stream vs cross-attention vs projection fusion.
**Data:** Flickr8k or Flickr30k, COCO Captions, a VQAv2 subset, and a subset of LLaVA's instruction data (check each license).

### Stage 1: CLIP from scratch, small (1–1.5 weeks)
**Before you start, you must be able to:** pass the P6 gate and the P12 Stage 1 contrastive loss.
**Steps:**
1. Image encoder (small ViT or ResNet) plus text encoder (small transformer) plus projections into one embedding space.
2. **Symmetric InfoNCE loss** with a learnable temperature. Implement it yourself.
3. Train on Flickr8k or Flickr30k captions.
4. Evaluate image→text and text→image retrieval (Recall@K).
5. **Zero-shot classification** on CIFAR-10 with prompts ("a photo of a {class}"). Compare prompt wordings.
6. Compare everything with pretrained CLIP.

**Done when:** retrieval and zero-shot results for your CLIP vs pretrained CLIP.
**Lecture:** "Introduction to Vision Language Models (VLM)" · "Contrastive learning for Vision Language Models".
**Read:** CLIP (arXiv 2103.00020).

### Stage 2: Build a NanoVLM (1.5 weeks)
**Before you start, you must be able to:** explain how a decoder-only language model generates text token by token (AI roadmap D-3, or P6 Stage 1).
**Steps:**
1. Frozen pretrained vision encoder (CLIP or SigLIP ViT).
2. Small pretrained language model (a few hundred million parameters).
3. A **projection** (MLP) mapping image patch features into the language model's embedding space as "visual tokens". Try reducing visual tokens (pooling or pixel shuffle) and measure the cost vs quality.
4. Train only the projection on COCO captions, then also unfreeze or LoRA the language model.
5. Evaluate captions with CIDEr and BLEU (and write their limits), plus a human check of 50 captions.

**Done when:** a working image-to-text model, the visual-token ablation, and caption metrics.
**Lecture:** "Build NanoVLM from scratch" · "Build Vision transformer and NanoVLM from scratch" (compilation).

### Stage 3: LLaVA-style instruction tuning (1.5 weeks)
**Before you start, you must be able to:** explain LoRA (AI roadmap L-2).
**Steps:**
1. Two-stage training: (1) align the projection on image–caption pairs; (2) instruction-tune with LoRA on visual question–answer conversations.
2. Evaluate on a VQAv2 subset (accuracy).
3. **Hallucination test:** POPE-style yes/no questions about objects that are and are not in the image. Report the false-yes rate.
4. Mitigate (for example add negative examples to training, or tighten the prompt) and re-measure.

**Done when:** VQA accuracy and hallucination rate before and after mitigation.
**Lecture:** "LLaVA paper: Comprehensive dissection".
**Read:** LLaVA (arXiv 2304.08485).

### Stage 4: How VLMs fuse vision and language (1.5 weeks)
**Before you start, you must be able to:** explain cross-attention vs self-attention.
**Steps:**
1. Read VisualBERT and Flamingo with three passes each. Write a one-page comparison.
2. **Single-stream (VisualBERT idea):** concatenate visual tokens and text tokens into one encoder.
3. **Gated cross-attention (Flamingo idea):** a Perceiver resampler turns image features into a fixed number of tokens; new cross-attention layers with **tanh gates initialized to zero** are inserted into a frozen language model. Explain why zero-init keeps the language model intact at the start.
4. **Projection (LLaVA idea):** your Stage 3 model.
5. Compare all three on the same small task (captioning or VQA subset) at a similar compute budget: quality, trainable parameters, memory, speed.
6. Integration demo: combine your P2 plant classifier and your VLM. The classifier gives the label; the VLM explains what in the image supports it. Measure how often the explanation matches the visible symptoms.

**Done when:** the fusion comparison table and the integration demo with an evaluation.
**Lecture:** "VisualBERT paper dissection" · "Flamingo paper: Comprehensive dissection" · "Introduction to Flamingo VLM".
**Read:** VisualBERT (arXiv 1908.03557). Flamingo (arXiv 2204.14198).

### Gate (Project 14)
- Write symmetric InfoNCE with learnable temperature from memory.
- Explain why Flamingo's gates start at zero.
- Compute how many visual tokens a ViT-L/14 at 336 px produces, and what that costs in context length.

---

# PROJECT 15: Capstone: Document Vision for DocLens (4–6 weeks)

**The problem, in plain words:** Bring everything together in DocLens (from your AI roadmap): users upload PDFs or phone photos of documents and can search and ask questions about text, tables and figures, with page citations.

**Uses:** scanner (P10), layout detection (P7), table and figure segmentation (P8), OCR (P5), embeddings and metric learning (P13), self-supervised features (P12), VLMs (P14).

### Stage 1: End-to-end pipeline (1 week)
Phone photo or PDF page → scanner → OCR → text chunks with page numbers → text retrieval → answer with citation. Measure each step separately with your DocLens golden set.

### Stage 2: Layout understanding (1–1.5 weeks)
Fine-tune a detector on DocLayNet or PubLayNet (title, text, table, figure, list). Report mAP per class. Crop tables and figures. Add table-structure recognition (rows and columns) for the table crops.

### Stage 3: Multimodal page retrieval (1.5–2 weeks)
This is MM-C in the AI roadmap. Compare OCR-text retrieval, CLIP/SigLIP single-vector page retrieval, and ColPali-style multi-vector retrieval on your golden set: Recall@K, nDCG, latency and storage. Add image-query search for figures.

### Stage 4: Production and evaluation (1–1.5 weeks)
VLM answers with page citations, the hallucination test from MM-D, deployment with monitoring, and a final write-up of the whole system.

**Done when:** the AI roadmap's MM-B, MM-C and MM-D gates pass using components you built in this file.

---

## 16. Concepts you will have touched

| Area | Concepts | Where |
| --- | --- | --- |
| Foundations | Convolution, output sizes, MLP, backprop, softmax, cross-entropy, SGD | P1 |
| Training | Optimizers, LR schedules, batch norm, dropout, weight decay, label smoothing, early stopping, sweeps, reproducibility | P2 |
| Data | EDA, deduplication, leakage, splits by group, augmentation, labeling guidelines, label QA, active learning, synthetic data | P2, P4, P5, P9 |
| Transfer | Feature extraction, fine-tuning, differential LR, gradual unfreezing, distillation, domain shift | P2, P3, P6 |
| CNN architectures | AlexNet, VGG, Inception, ResNet, DenseNet, SqueezeNet, MobileNet, EfficientNet, NAS | P3 |
| Transformers | Self-attention, QKV, causal mask, multi-head, ViT, DeiT, Swin | P6 |
| Detection | Proposals, RoI Pool/Align, anchors, RPN, FPN, YOLO, focal loss, DETR, Hungarian matching, mAP | P4, P7 |
| Tracking | Kalman filter, SORT, ByteTrack, MOTA, IDF1, HOTA | P4 |
| OCR | Rectification, CRNN, CTC, CER | P5 |
| Segmentation | U-Net, ResUNet, Attention U-Net, UNet++, Dice, Mask R-CNN, watershed, SAM | P8 |
| Video | Pose, temporal models, optical flow, 3D CNNs, TimeSformer | P9 |
| Geometry and 3D | Harris, SIFT, RANSAC, homography, calibration, PnP, stereo, monocular depth, SfM, NeRF, Gaussian splatting | P10 |
| Generative | Autoencoders, anomaly detection, VAE, ELBO, DDPM, DDIM, FID, guidance, latent diffusion, LoRA | P11 |
| Self-supervised | SimCLR, MAE, I-JEPA, DINO, linear probe | P12 |
| Retrieval | Metric learning, triplet, ArcFace, FAISS, HNSW, PQ | P13 |
| Multimodal | CLIP, NanoVLM, LLaVA, Flamingo, VisualBERT, hallucination | P14 |
| Trustworthiness | Grad-CAM, calibration, out-of-distribution rejection, privacy | P2, P4, P5, P9 |
| Deployment | FastAPI, Docker, ONNX, TensorRT, quantization, pruning, real-time pipelines, edge latency | P2, P3, P4, P9 |

---

## 17. Suggested schedule

| Months | Projects | Notes |
| --- | --- | --- |
| 1 | P1, P2 (stages 1–2) | Pass the P1 gate in week 1–2 |
| 2 | P2 (stages 3–4), P3 (stages 1–2) | P2 is a portfolio piece |
| 3 | P3 (stages 3–4), P4 (stages 1–2) | |
| 4 | P4 (stages 3–4), P5 | P4 is a portfolio piece |
| 5 | P6 | Attention and ViT; unlocks most later projects |
| 6 | P7 | |
| 7 | P8, start P10 | |
| 8 | P9, finish P10 | |
| 9–10 | P11, P12 | |
| 11 | P13 | |
| 12–13 | P14, P15 | Ends in the MM-08 multimodal retrieval system |

At about 20–25 hours a week this is roughly 12–13 months for everything. Use the fast lane in Section 1 if you want MM-08 sooner. Keep the job priority from your AI roadmap: AI integration and AI systems first.

---

## 18. Every lecture in your playlist, mapped

Use these only after you have attempted the stage (Section 0).

| Lecture (Vizuara playlist) | Project · Stage |
| --- | --- |
| Computer Vision from Scratch, course launch | Optional overview; skip |
| Introduction to Computer Vision, Lecture 1 | P1 · 1 |
| Introduction to filters and convolution, Lecture 2 | P1 · 1 |
| Input, output and filter dimensions in 2D convolution | P1 · 1 |
| A simple neural network for computer vision, Lecture 3 | P1 · 2 |
| Neural network for image classification, Lecture 4 | P1 · 3, P2 · 1 |
| Hyperparameter Tuning Like a Pro: W&B, Lecture 5 | P2 · 2 |
| Overfit prevention: Regularization, Dropout, Early Stopping, Batch Normalization | P2 · 2 |
| Transfer learning: pretrained embedding, fine-tuning, differential learning | P2 · 3 |
| AlexNet | P3 · 1 |
| VGGNet | P3 · 1 |
| GoogleNet (Inception V1) | P3 · 2 |
| ResNet Explained | P3 · 2 |
| The Story of SqueezeNet | P3 · 3 |
| MobileNet | P3 · 3 |
| DenseNet and EfficientNet | P3 · 3 |
| NASNet | P3 · 4 |
| A Historical Journey through CNNs 2010–2025 | P3 · 4 |
| Hands on Computer Vision Bootcamp, Day 1 | P4 · 1 |
| Object tracking and Counting, OpenCV + YOLO | P4 · 2 |
| A beginners introduction to YOLO | P4 · 2, P7 · 3 |
| Roboflow: end-to-end computer vision pipeline | P4 · 3 |
| Computer Vision Bootcamp, full 12-hour series | Reference only for P4, P7, P8; do not watch end to end |
| YOLO + OCR for License Plate Recognition | P5 · 1 |
| Transformers for Vision and Multimodal LLMs, Lecture 1 | P6 · 1 |
| How transformer took over computer vision? | P6 · 1 |
| The journey of a single token | P6 · 1 |
| From RNNs to Transformers: attention mechanism | P6 · 1 |
| Introduction to self attention | P6 · 1 |
| Q, K, V intuition | P6 · 1 |
| Understanding causal attention | P6 · 1 |
| Introduction to Multi head attention | P6 · 1 |
| Implementing multi head attention with tensors | P6 · 1 |
| Hand-calculate how GPT-3 has 175B parameters | P6 · 1 |
| Introduction to Vision Transformer (ViT) | P6 · 2 |
| Coding a Vision Transformer from scratch using PyTorch | P6 · 2 |
| Build Vision Transformer ViT From Scratch | P6 · 2 |
| Vision Transformer paper dissection | P6 · 2 |
| Coding DeiT from scratch | P6 · 3 |
| Dissecting DeiT paper | P6 · 3 |
| Introduction to Swin transformer | P6 · 4 |
| Swin transformer paper dissection | P6 · 4 |
| Coding Swin transformer from scratch | P6 · 4 |
| Swin full compilation; ViT + DeiT + Swin 10-hour compilation | Duplicates of the above; skip |
| Object Detection using R-CNN, Fast R-CNN, Faster R-CNN | P7 · 1–2 |
| Detection Transformer DETR intuition | P7 · 4 |
| Coding Detection Transformer (DETR) | P7 · 4 |
| DETR full 4-hour compilation | Duplicate; skip |
| UNet: the 2015 model | P8 · 1 |
| UNet and its Family | P8 · 2 |
| Introduction to Mask R-CNN | P8 · 3 |
| Segment Anything Model (SAM) | P8 · 4 |
| Transformers for Detection and Segmentation: DETR and SAM (compilation) | P7 · 4, P8 · 4 (reference) |
| Build and deploy fall detection, Roboflow + Streamlit | P9 · 1 |
| TimeSformer from scratch | P9 · 3 |
| Autoencoder from scratch in 60 minutes | P11 · 1 |
| Variational Autoencoder (VAE) from scratch | P11 · 2 |
| Autoencoder + VAE 3-hour compilation | Duplicate; skip |
| Diffusion model (DDPM) Part 1: theory | P11 · 3 |
| Diffusion model (DDPM) Part 2: coding | P11 · 3 |
| DDPM 3-hour compilation | Duplicate; skip |
| Reading JEPA paper | P12 · 3 |
| Introduction to Vision Language Models | P14 · 1 |
| Contrastive learning for Vision Language Models | P12 · 1, P14 · 1 |
| Build NanoVLM from scratch | P14 · 2 |
| Build ViT and NanoVLM, 6-hour compilation | Duplicate; skip |
| LLaVA paper dissection | P14 · 3 |
| VisualBERT paper dissection | P14 · 4 |
| Flamingo paper dissection | P14 · 4 |
| Introduction to Flamingo VLM | P14 · 4 |

**Topics added beyond the playlist:** geometry and 3D vision (P10), multi-object tracking theory and metrics (P4), OCR with CTC (P5), anomaly detection (P11), SimCLR, MAE and DINO (P12), metric learning and vector search (P13), calibration and out-of-distribution rejection (P2), annotation quality and active learning (P4), model compression and edge deployment (P3, P4).

---

## 19. Progress tracker

| Project | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Gate |
| --- | --- | --- | --- | --- | --- |
| P1 Pixels to Predictions | ☐ | ☐ | ☐ | ☐ | ☐ |
| P2 Plant Disease | ☐ | ☐ | ☐ | ☐ | ☐ |
| P3 CNN Architecture Lab | ☐ | ☐ | ☐ | ☐ | ☐ |
| P4 Traffic Analytics | ☐ | ☐ | ☐ | ☐ | ☐ |
| P5 License Plates | ☐ | ☐ | ☐ | ☐ | ☐ |
| P6 Vision Transformers | ☐ | ☐ | ☐ | ☐ | ☐ |
| P7 Detection Internals | ☐ | ☐ | ☐ | ☐ | ☐ |
| P8 Segmentation | ☐ | ☐ | ☐ | ☐ | ☐ |
| P9 Video | ☐ | ☐ | ☐ | ☐ | ☐ |
| P10 Geometry and 3D | ☐ | ☐ | ☐ | ☐ | ☐ |
| P11 Generative | ☐ | ☐ | ☐ | ☐ | ☐ |
| P12 Self-Supervised | ☐ | ☐ | ☐ | ☐ | ☐ |
| P13 Visual Search | ☐ | ☐ | ☐ | ☐ | ☐ |
| P14 Vision-Language | ☐ | ☐ | ☐ | ☐ | ☐ |
| P15 Capstone | ☐ | ☐ | ☐ | ☐ | ☐ |
