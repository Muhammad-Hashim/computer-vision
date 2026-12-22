# The Evolution of Computer Vision: Models, Architectures and Algorithms

**A chronological technical guide from CNNs to video foundation models, generative AI and 3D reconstruction**  
**Research cut-off:** 22 December 2026  
**Format:** Markdown edition, expanded with a dedicated 2021–2026 video-research survey.

> **Scope note:** This is a curated learning guide, not a leaderboard or an exhaustive catalogue of every model checkpoint. The added video section gives extra weight to research from the last five years, including NVIDIA research on video diffusion, long-context understanding, world models and inference acceleration.

## Contents

- Executive overview
- Foundations: CNNs and image representations
- Classification backbones
- Background subtraction and video foundations
- Object detection
- Segmentation
- Keypoints, landmarks and pose
- Multi-object tracking
- Transformers and early video understanding
- OCR and visual text
- Vision-language models
- Generative vision and diffusion
- 3D computer vision
- **Modern video research and models (2021–2026)**
- System design, practical selection and evaluation
- Name-resolution notes
- Conclusion
- References

## Executive overview

Computer vision did not evolve as one straight line of increasingly powerful neural networks.

The central progression is from hand-designed image processing and early convolutional networks, through deeper and more efficient CNNs, to multi-stage detection systems, encoder-decoder segmentation, tracking-by-detection, vision transformers, foundation models, diffusion systems and neural 3D representations. Later systems did not simply replace earlier ones.

This guide uses the first widely cited paper or public presentation as the milestone year. A paper can appear as a preprint in one year and as a conference or journal publication later; the year shown is therefore a research-era marker, not necessarily the exact date a production implementation became available.

### How to read the timeline

A model is not the same thing as a task or a software tool. CNN, Transformer, autoencoder and diffusion model describe broad learning families. AlexNet, ResNet, U-Net and TimeSformer are architectures. YOLO, RetinaNet and DETR are detection systems. SORT and ByteTrack are multi-object tracking methods that commonly consume detections from a separate detector. MOG2 is a classical statistical background-subtraction algorithm.

| Period / year | Milestone | Main idea / problem |
| --- | --- | --- |
| 1998 | LeNet-5 / CNN foundations | Learn spatial filters and hierarchical visual features from pixels. |
| 2004–2006 | Adaptive Gaussian-mixture background subtraction (MOG2) | Separate moving foreground from a changing video background. |
| 2012 | AlexNet | Large-scale GPU-trained CNN makes deep image classification dominant. |
| 2014 | VGGNet, GoogLeNet / Inception, R-CNN | Depth with small filters; multi-scale modules; CNN-based region detection. |
| 2015–2017 | ResNet, Fast/Faster R-CNN, YOLO, U-Net, RetinaNet, Mask R-CNN | Train deeper networks; detect, segment and localize objects efficiently. |
| 2016–2021 | SORT, DeepSORT, ByteTrack | Associate detections across frames and preserve object identities. |
| 2016–2019 | SqueezeNet, DenseNet, MobileNet, EfficientNet | Reduce compute, improve feature reuse and scale accuracy efficiently. |
| 2020–2024 | ViT, DETR, TimeSformer, RT-DETR | Bring attention and Transformers into image, video and detection tasks. |
| 2021–2024 | CLIP, BLIP, BLIP-2, ImageBind, Florence-2, FastCLIP | Align visual representations with language and other modalities. |
| 2013–2024 | VAE, GAN, diffusion, latent diffusion, DiT, SiT, Imagen | Learn image distributions and generate/edit visual content. |
| 2016–2023 | COLMAP, NeRF, 3D Gaussian Splatting | Recover cameras and scenes, then render unseen viewpoints. |

## 1. Foundations: what a CNN learns

### CNNs — the general architecture family

A convolutional neural network (CNN or ConvNet) is a neural network designed to exploit the spatial structure of images. A convolutional layer applies learned filters to local regions. Early filters often respond to edges, orientations and simple textures; deeper layers combine those responses into motifs, object parts and class-specific patterns.

A common classification CNN contains a feature extractor followed by a pooling operation and a classification head. For detection or segmentation, the network may preserve spatial feature maps and add task-specific heads. This distinction matters: a CNN is not one model that performs every vision task automatically.

The classic CNN story is often anchored by LeNet-5, which demonstrated gradient-based convolutional learning for handwritten document recognition. Its convolution and subsampling stages learned features directly from image pixels, reducing reliance on manually engineered descriptors. LeNet was small by modern standards, but it established the pattern of alternating feature extraction and spatial reduction that later architectures expanded. [1]

## 2. The classification backbone era: 2012–2019

### AlexNet (2012)

AlexNet made deep CNNs impossible to ignore. Krizhevsky, Sutskever and Hinton trained a large convolutional network on ImageNet and reported a major improvement over earlier image-classification systems. The design used five convolutional layers followed by fully connected layers, ReLU activations, max pooling, dropout and GPU acceleration. It also used data augmentation and local response normalization. [2]

AlexNet’s limitations were equally instructive. Its fully connected layers carried many parameters, its architecture was relatively coarse, and it required substantial memory and compute. Yet it provided a reproducible starting point for transfer learning: train a network on a broad dataset, then reuse the learned visual features for a narrower task.

### VGGNet (2014)

VGGNet, developed by the Visual Geometry Group at Oxford, asked a simple question: what happens when the network becomes deeper but each convolution uses a small 3 × 3 filter? VGG-16 and VGG-19 stacked repeated convolution blocks with pooling between stages. Two 3 × 3 convolutions can cover a receptive field similar to a larger filter while inserting an additional nonlinear transformation. [3]

VGG’s strength was simplicity and strong transferable features. Its weakness was cost: VGG-16 has a large parameter count, especially in its fully connected layers, and is expensive in memory and inference compared with later models. It is still useful as a teaching architecture and historical baseline, but it is rarely the best default for a new latency- or memory-constrained deployment.

### GoogLeNet and Inception (2014)

GoogLeNet is the particular network submitted to the 2014 ImageNet challenge using the Inception design. The Inception module processes features through parallel branches, such as 1 × 1, 3 × 3 and 5 × 5 convolutions and pooling, then concatenates the outputs. [4]

The phrase “Efficient GoogLeNet” is not the standard name of a separate canonical architecture. The historically accepted name is GoogLeNet, also called Inception-v1. EfficientNet is a later, distinct family from 2019. This distinction matters because their design principles differ: Inception uses multi-branch blocks and bottleneck projections; EfficientNet uses compound scaling of depth, width and input resolution.

### ResNet (2015)

Residual Networks addressed the optimization problem that appeared when researchers simply kept adding layers. Very deep plain networks could become harder to train and sometimes showed a degradation problem: adding layers increased training error rather than improving it. ResNet introduced skip or identity connections. [5]

This small architectural change made very deep networks practical, with the original work evaluating networks up to 152 layers. ResNet became a backbone for classification, detection, segmentation and many other tasks. The lesson is that depth alone is not a solution; information and gradients must travel through the network in a way that makes optimization stable.

### SqueezeNet (2016)

SqueezeNet focused on model size rather than simply increasing depth. Its Fire modules first “squeeze” channels with 1 × 1 convolutions, then “expand” using a mix of 1 × 1 and 3 × 3 convolutions. The purpose was to reduce parameters while retaining useful feature capacity. [6]

Parameter count is not the same as actual speed. A model can have few parameters but still run slowly if its operators are poorly supported by the target hardware or require expensive memory movement. SqueezeNet is therefore an important compact-model design, not a universal guarantee of low latency on every device.

### DenseNet (2016; conference publication 2017)

DenseNet connected each layer to all earlier layers within a dense block. A layer receives the concatenation of preceding feature maps and contributes new maps for later layers. This encourages feature reuse and creates short paths through which gradients can flow. [7]

### MobileNet (2017 onward)

MobileNet was designed for mobile and embedded vision. Its central operation is the depthwise-separable convolution: a depthwise convolution applies one spatial filter per channel, then a pointwise 1 × 1 convolution mixes channels. This can greatly reduce multiply-add operations compared with a standard convolution. Width and resolution multipliers let developers trade accuracy for model size and computational cost. [8]

MobileNet is suitable for on-device classification, detection, lightweight segmentation and applications where sending every image to a server is impractical. The trade-off is reduced capacity relative to larger backbones, and the best variant depends on the target processor, quantization support, input size and latency budget.

### EfficientNet (2019)

EfficientNet formalized compound scaling. Instead of arbitrarily making a network deeper, wider or higher-resolution, it scales all three dimensions together using a compound coefficient. The authors used neural architecture search to obtain a baseline model and then expanded it into EfficientNet-B0 through larger variants. [9]

EfficientNet became a strong classification and transfer-learning family. Its later variants and related EfficientNetV2 designs targeted improved training speed and hardware efficiency. The model family is not automatically best for detection or segmentation: a backbone must be integrated with a task head, and the feature pyramid, resolution and runtime constraints can change the comparison.

## 3. Video foundations and background subtraction

### MOG2 — adaptive Gaussian mixture background subtraction (2004–2006)

MOG2 is not a CNN. It belongs to classical video analysis. The method models the recent history of each pixel with a mixture of Gaussian distributions. A pixel is classified as background when its current value matches one of the distributions treated as part of the background; otherwise it may be marked as foreground. [10]

MOG2 is useful for fixed-camera surveillance, traffic analysis, simple motion detection and separating moving objects from a mostly stationary scene. It does not identify what the foreground object is. Shadows, camera motion, sudden illumination changes, camouflage and crowded scenes can cause errors.

## 4. Object detection: from region proposals to one-stage and Transformer detectors

Object detection returns both a category and a location, typically a bounding box. A detector must answer “what is present?” and “where is each instance?” Two historical families are two-stage detectors, which first generate candidate regions and then classify/refine them, and one-stage detectors, which predict classes and boxes densely in one pass.

### R-CNN (2014)

The original R-CNN pipeline generated region proposals using a separate algorithm, warped each candidate region to a fixed size, and ran a CNN to extract features before classifying the region. It showed that deep learned features could substantially improve object detection, but it was computationally expensive because each proposed region required CNN processing. [11]

### Fast R-CNN (2015)

Fast R-CNN improved efficiency by computing a convolutional feature map for the entire image once, then using RoI pooling to extract a fixed-size feature for each region proposal. Classification and bounding-box regression were trained jointly. This removed the repeated full CNN pass over every candidate region and simplified training. [12]

### Faster R-CNN (2015)

Faster R-CNN replaced the external proposal generator with a Region Proposal Network (RPN) that shares convolutional features with the detector. The RPN predicts objectness and candidate boxes; the Fast R-CNN-style head classifies and refines those proposals. This made the region proposal stage trainable and integrated it into one network. [13]

### YOLO (first paper 2016; family continues)

YOLO means “You Only Look Once.” The original YOLO formulation cast detection as a single regression problem: one neural network processes the full image and predicts bounding boxes and class probabilities in one evaluation. This unified design made real-time detection a central goal. The first version was fast, but early versions had weaknesses in localization and small-object detection. [14]

YOLO is a family rather than one fixed model. “YOLO” can refer to the 2016 paper, later research versions, or specific open-source implementations whose numbering and maintenance are not always controlled by the original authors. When evaluating a YOLO release, identify the exact repository, paper, model scale, input size and export path.

### RetinaNet (2017)

One-stage detectors can generate an enormous number of easy background examples compared with the relatively few positive object locations. This foreground-background imbalance can dominate training. RetinaNet introduced focal loss, which down-weights well-classified examples and focuses the optimization on hard examples. The detector uses a feature pyramid and dense anchor-based predictions. [15]

Focal loss is broader than RetinaNet: it is a loss-function idea used in other imbalanced classification and detection settings. RetinaNet remains historically important because it helped close the perceived accuracy gap between one-stage and two-stage detectors.

### DETR and RT-DETR (2020 and 2023)

DETR reframed object detection as direct set prediction. A CNN backbone extracts image features; a Transformer encoder-decoder and a fixed set of learned object queries predict object categories and boxes. Bipartite matching assigns predictions to ground truth during training, reducing reliance on hand-designed anchors and conventional non-maximum suppression. [16]

RT-DETR means Real-Time DEtection Transformer. It is a later Transformer detector designed to improve real-time performance while preserving end-to-end detection. It belongs to the modern detector family rather than being an older CNN model.

## 5. Segmentation: predicting pixels, not just boxes

Image segmentation assigns a class or instance identity to pixels. Semantic segmentation labels each pixel by category; instance segmentation separates individual objects of the same category; panoptic segmentation combines both. A detector can say “a person is here,” while a segmentation model traces the person’s visible silhouette.

### U-Net (2015)

U-Net was introduced for biomedical image segmentation, where annotated training images can be scarce and boundaries matter. It uses a contracting encoder path to capture context and a symmetric expanding decoder path to recover spatial detail. Skip connections transfer high-resolution features from encoder stages to matching decoder stages. Strong data augmentation helps it train effectively from relatively few annotated images. [17]

U-Net is a design pattern, not one immutable checkpoint. Developers commonly replace its encoder with a pretrained ResNet, EfficientNet or Transformer backbone, and adjust loss functions for class imbalance. Its strength is detailed pixel prediction; its limitations include sensitivity to annotation quality, object-scale variation and the need to define an output mask for every target class or structure.

### Mask R-CNN (2017)

Mask R-CNN extends Faster R-CNN with a parallel mask-prediction branch for each detected object. The detector first finds object instances; the mask head predicts a pixel-level mask within each region of interest. The paper also showed that the framework could be adapted for human keypoint prediction. [18]

Its two-stage structure makes it more computationally demanding than many real-time segmentation alternatives. It is useful when instance separation and mask quality are more important than maximum frames per second.

### Attention U-Net (2018)

Attention U-Net added attention gates to the U-Net skip pathways. The gates learn to emphasize spatial regions likely to contain the target structure and suppress irrelevant activations. The original work focused on medical structures such as the pancreas, whose shape and location vary across scans. [19]

### U-Net++ (2018 preprint; 2019–2020 publication path)

U-Net++ redesigned the skip pathways using nested and dense connections to reduce the semantic gap between encoder and decoder features at different scales. It also used deep supervision and explored pruning to control inference cost. The objective was to make feature fusion more flexible and allow networks of different effective depths to share learning. [20]

## 6. Keypoints, landmarks and pose estimation

Keypoint estimation predicts coordinates for meaningful points rather than a box or dense mask. Human-pose systems estimate joints such as shoulders, elbows, hips and knees; facial landmark systems estimate eyes, nose, mouth and contour points; local-feature systems find repeatable corners or interest points for matching images.

### ERT — Ensemble of Regression Trees (2014)

In facial landmark alignment, ERT commonly refers to an Ensemble of Regression Trees. It predicts landmark positions by applying a sequence of learned regression trees to image features and current landmark estimates. The approach became known for very fast face alignment and is a classical machine-learning method, not a deep CNN. [47]

### OpenPose and modern human-pose systems (2017 onward)

OpenPose popularized real-time multi-person 2D pose estimation using Part Affinity Fields. Rather than first detecting a separate skeleton for each person, the method predicts body-part confidence maps and association fields that connect joints belonging to the same person. This bottom-up design can handle multiple people in one image. [21]

HRNet (2019) took a different architectural route: it maintains high-resolution feature representations through parallel multi-resolution branches and repeatedly exchanges information between them. This helps preserve precise spatial information for human-pose estimation, where small coordinate errors matter. [49]

Keypoint models are used in sports analysis, ergonomics, action recognition, gesture interfaces, animation and safety monitoring. Their failures often arise from occlusion, unusual poses, camera angles, clothing, low resolution and domain shift. A pose estimate is a geometric prediction with uncertainty, not proof that a joint is physically visible or correctly identified.

### R2D2 (2019) — local feature detection and description

R2D2 stands for Repeatable and Reliable Detector and Descriptor. It jointly learns where local keypoints should be detected and how image patches around those points should be represented for matching. It also predicts whether a local descriptor is discriminative enough to trust. R2D2 is used in image matching, visual localization and structure-from-motion pipelines. [22]

## 7. Multi-object tracking: keeping identities across frames

Object detection works frame by frame. Tracking adds temporal continuity: the system must decide whether a detection in the current frame belongs to an object seen earlier, whether an object has disappeared temporarily, and when a new identity should be created. Many trackers follow tracking-by-detection: a detector produces boxes, then a tracker associates those boxes over time.

### SORT (2016)

SORT, or Simple Online and Realtime Tracking, combines a Kalman filter with Hungarian-algorithm assignment. The Kalman filter predicts the next position and velocity of each track; association matches predicted tracks to new detections using bounding-box overlap. Its appeal is simplicity and speed. [23]

### DeepSORT (2017)

DeepSORT extends SORT with an appearance descriptor learned for person re-identification. The system compares visual embeddings as well as motion, making it more robust when people are temporarily occluded or cross paths. The main engineering lesson is modularity: keep the simple motion model, but improve the association metric with learned visual information. [24]

### ByteTrack (2021)

ByteTrack addresses a common failure in tracking pipelines: low-confidence detections are often discarded even when they represent a real object that is blurred or partially occluded. ByteTrack first associates high-confidence detections, then uses lower-confidence boxes to recover remaining tracklets when their overlap supports a match. This helps reduce fragmented trajectories and missed identities. [25]

The word “BiTrack” in the supplied list is most likely ByteTrack. In current practice, ByteTrack, DeepSORT and SORT are not replacements for YOLO or Faster R-CNN: the detector says what and where; the tracker links detections over time. A realistic evaluation should report detection quality as well as tracking measures such as IDF1, HOTA, MOTA and identity switches.

## 8. Transformers and video understanding

### Vision Transformer — ViT (2020 preprint; ICLR 2021)

ViT applies a Transformer directly to image patches. An image is divided into fixed-size patches; each patch is projected into an embedding and treated like a token in a sequence. Self-attention allows the model to relate distant regions, unlike the local receptive fields of early CNN layers. [26]

ViT shifted the field toward large-scale pretraining and transferable visual representations. It did not make CNNs obsolete: CNNs often retain useful inductive biases and can be more data- or compute-efficient in smaller settings. Hybrid CNN-Transformer models and hierarchical Transformers emerged to balance local structure, global context and practical feature-map resolution.

### TimeSformer (2021)

TimeSformer adapts the Transformer to video by processing frame-level patches and learning attention across space and time. It explored divided attention, where spatial and temporal attention are applied separately rather than as one very large joint operation. This makes video understanding less dependent on 3D convolutions and supports learning relationships across longer clips. [27]

Video models must handle a much larger input than image models because a clip contains many frames. Sampling strategy, clip length, frame rate, temporal resolution and memory use can dominate performance. A model that recognizes actions in trimmed clips is not automatically a real-time surveillance tracker; these are different benchmarks and product requirements.

### RT-DETR and later real-time Transformer detectors (2023 onward)

RT-DETR reflects a broader effort to combine Transformer-based set prediction with deployment-level speed. DETR established an end-to-end detection formulation; subsequent variants worked on convergence, feature scale and computational cost. RT-DETR is designed to offer real-time detection while retaining Transformer-based prediction.

## 9. OCR and visual text understanding

Optical character recognition (OCR) converts text in an image or scanned document into machine-readable characters. OCR is a task pipeline, not a single model. A system may need text detection, region rectification, recognition, reading-order estimation, language-model correction and layout understanding. Printed documents, handwriting, receipts, street signs, curved text and low-quality mobile photographs create very different problems.

Traditional OCR relied on segmentation, handcrafted descriptors and character classifiers. Deep systems often combine CNN feature extraction with sequence models.

CRNN (2015) combined convolutional feature extraction, recurrent sequence modeling and transcription in one trainable architecture. It can recognize variable-length text without manually segmenting every character, making it an influential early deep-learning approach for scene-text recognition. [48]

TrOCR (2021) moved text recognition toward pretrained Transformers. It uses an image Transformer as an encoder and a text Transformer as a decoder, treating recognition as sequence generation. This architecture can exploit large-scale pretraining and fine-tuning for printed, handwritten and scene text. [28] Modern OCR systems may additionally use detection transformers, language models and document-understanding components.

## 10. Vision-language models and multimodal learning

A vision-language model (VLM) connects visual representations with natural language. Instead of learning only a fixed set of labels, it can align an image with a caption, retrieve images from text, answer questions about an image, describe a scene or follow a visual instruction.

### CLIP (2021)

CLIP — Contrastive Language–Image Pre-training — learns image and text embeddings from paired examples. During training, it brings the embedding of an image closer to its matching caption and pushes it away from mismatched captions. At inference, a user can provide textual class descriptions and compare them with image embeddings, enabling zero-shot classification without training a dedicated classifier for every class. [29]

CLIP is powerful for semantic retrieval, open-vocabulary classification and image-text similarity, but similarity is not the same as reliable understanding. It can miss spatial relationships, count incorrectly, associate text with the wrong object, and inherit biases or gaps from web-scale training data. It should not be treated as a precise substitute for a detector, OCR engine or grounded reasoning system.

### ALIGN, FLIP and contrastive training

ALIGN is a related large-scale vision-language representation-learning approach that used noisy image-alt-text pairs at very large scale. Its contribution showed that data scale can compensate for some annotation noise and support image-text retrieval and zero-shot transfer. [30] FLIP, published as a 2022 preprint, means Fast Language-Image Pre-training.

These methods are not interchangeable architectures. CLIP is the best-known contrastive image-text learning framework; ALIGN scales this idea with noisy web supervision; FLIP changes the training efficiency of CLIP-style learning. The common objective is alignment between image and language representations, typically using contrastive losses over matched and mismatched pairs.

### Triplet loss and metric learning

Triplet loss is a training objective rather than a standalone model. It uses an anchor sample, a positive sample from the same identity or class, and a negative sample from a different identity or class. The objective encourages the anchor embedding to be closer to the positive than to the negative by at least a margin.

This connects back to DeepSORT and R2D2. DeepSORT uses learned appearance embeddings for associating the same person across frames; local feature methods learn descriptors for matching image regions. In both cases, the aim is to create a representation in which visual similarity corresponds to the relationship the system needs to preserve.

### BLIP (2022), BLIP-2 and Q-Former (2023)

BLIP (2022) was designed to support both vision-language understanding and text generation. It uses captioning and filtering to improve learning from noisy image-text pairs and supports tasks such as image-text retrieval, captioning and visual question answering. [32] BLIP-2 (2023) connects a frozen image encoder and a frozen large language model with a lightweight Querying Transformer, or Q-Former. The Q-Former learns query vectors that extract a compact, text-relevant representation from the image encoder, avoiding the cost of fully retraining both large models. [33]

“Qualify” in the supplied list may refer to Q-Former, but that spelling is not a standard model name. Q-Former is a component in BLIP-2, not a complete VLM on its own. This is an important distinction: the image encoder sees the image; Q-Former selects and compresses visual information; the language model generates the response.

### ImageBind (2023)

ImageBind extends shared embedding learning beyond image and text. It aligns six modalities: image, text, audio, depth, thermal data and inertial measurement signals. Its key idea is that image-paired data can act as a bridge between modalities, creating a shared representation space even when every pair of modalities is not directly observed together. [34]

“Airport” in the provided list does not map confidently to a recognized method. ImageBind and ALIGN are plausible topics in the same multimodal sequence, but neither is a verified correction of that spoken word. They are included as relevant, documented milestones rather than claimed as the intended spelling.

### Florence-2 (2023 preprint; CVPR 2024) and specialized VLMs

Florence-2 is a vision foundation model built around a unified, prompt-based representation for many tasks. Text prompts can specify captioning, object detection, grounding or segmentation, and the model emits task-appropriate outputs. Its training used a large collection of visual annotations. [35]

“Narrow VLM” is best treated as a category, not a canonical architecture: a specialized VLM is optimized for a limited domain or task, such as medical imaging, industrial inspection, retail products or document understanding. A narrow system can outperform a general VLM on its own domain when labels, terminology and evaluation are carefully controlled. Generality is not automatically accuracy.

FastCLIP (2024) is a suite of optimization techniques for training CLIP-style models with more limited compute. It focuses on distributed optimization, gradient reduction and update strategies so large-scale contrastive training becomes more accessible. [36]

### VLM versus vLLM

The abbreviation should be written carefully. VLM usually means vision-language model. “vLLM” is also the name used by a high-throughput inference and serving engine for large language models; that software is not itself a computer-vision architecture. A VLM may be served using an inference engine, but the model and the serving runtime are different layers of a system.

## 11. Generative vision: autoencoders, VAEs, GANs and diffusion

### Autoencoders (AE)

An autoencoder learns to compress an input into a latent representation and reconstruct the input from that representation. The encoder maps an image to a latent code; the decoder maps the code back to an image. Training typically minimizes a reconstruction loss, sometimes with perceptual or adversarial terms.

### Variational Autoencoder — VAE (2013)

A VAE makes the latent representation probabilistic. Instead of producing one fixed code, the encoder predicts parameters of a latent distribution, commonly a mean and variance. Training combines reconstruction quality with a regularization term that encourages the learned latent distribution to remain close to a prior such as a standard Gaussian. [37]

“VEA” in the notes is almost certainly a transposition of VAE. A VAE is not a separate category from autoencoders; it is a probabilistic autoencoder formulation. Many latent diffusion pipelines use a pretrained autoencoder or VAE to compress images before training the denoising model.

### Generative Adversarial Networks — GANs (2014)

GANs train two networks in competition. The generator creates synthetic samples; the discriminator attempts to distinguish generated samples from real training data. The generator improves by learning to fool the discriminator. GANs produced major advances in realistic image synthesis, super-resolution, image translation and face generation. [38]

### Diffusion models and DDPM (2020)

Diffusion models learn to reverse a gradual noising process. During training, noise is added to data in controlled steps; a neural network learns to predict and remove the noise at different time steps. During generation, the model starts from noise and repeatedly denoises it into an image. [39]

Compared with GANs, diffusion models are often more stable to train and can cover diverse distributions well, but the iterative sampling process can require many network evaluations. Research has therefore focused on better samplers, distillation, consistency methods, flow matching and architectures that improve quality per unit of compute.

### Latent Diffusion Models (LDMs, 2021–2022)

Latent diffusion moves the denoising process from pixel space into the compressed latent space of a pretrained autoencoder. The image encoder compresses pixels into a smaller spatial representation; the diffusion model learns to denoise that representation; the decoder converts the final latent back to an image. This reduces compute while preserving much of the visual detail. [40]

Latent diffusion is a framework, not a single checkpoint. Output quality depends on the autoencoder, denoiser, text encoder, conditioning, data, sampling schedule and fine-tuning. The compression stage can also lose fine detail or produce artifacts, especially when the latent resolution is too small for the task.

### Imagen (2022)

Imagen is a text-to-image diffusion system that combines a large pretrained text encoder with image diffusion and super-resolution stages. Its research highlighted the role of language understanding in prompt-to-image alignment: scaling the text encoder could improve both image fidelity and the correspondence between prompt and output. [41]

### Diffusion Transformer — DiT (2022)

DiT replaces the commonly used U-Net denoising backbone with a Transformer operating on latent image patches. The work studied how increasing model size and computational complexity affected generation quality and found that larger Transformer models could scale effectively. [42]

### SiT (2024)

SiT means Scalable Interpolant Transformers. It builds on DiT and studies flow- and diffusion-based generative models using an interpolant framework that connects distributions in different ways. The work explores choices such as continuous or discrete time, training objectives, deterministic or stochastic sampling and diffusion coefficients. It is a newer generative-model family, not a segmentation network. [43]

“DTN” is not sufficiently specific to identify a canonical computer-vision model. It may have been intended to refer to DiT (Diffusion Transformer), but this cannot be confirmed from the spelling alone. The guide therefore explains DiT and SiT separately and does not invent a DTN definition.

## 12. 3D computer vision: COLMAP, NeRF and Gaussian Splatting

### COLMAP and Structure-from-Motion (2016)

COLMAP is an open-source pipeline for Structure-from-Motion (SfM) and Multi-View Stereo (MVS). Given multiple images of a scene, SfM detects and matches visual features, estimates camera poses and reconstructs a sparse 3D point cloud. Bundle adjustment jointly refines camera parameters and 3D points to reduce reprojection error. MVS can then estimate denser geometry. [44]

### Neural Radiance Fields — NeRF (2020)

NeRF represents a scene with a neural function that maps a 3D position and viewing direction to volume density and emitted color. To render a camera view, the system samples points along rays and integrates their predicted density and color using volume rendering. [45]

NeRF’s strengths are continuous scene representation and view synthesis quality. Its original form can be slow to train and render, and it relies on accurate camera poses and sufficient multi-view coverage. Follow-up methods accelerated rendering, improved training, handled larger scenes and generalized across scenes. NeRF is best understood as a family of neural scene representations, not one fixed implementation.

### 3D Gaussian Splatting (2023)

3D Gaussian Splatting represents a scene as many explicit 3D Gaussian primitives. Each Gaussian has a position, covariance or shape, opacity and appearance parameters. The method optimizes these primitives from calibrated images and renders them by projecting and blending their screen-space contributions. Adaptive density control adds, removes or adjusts Gaussians where needed. [46]

Gaussian Splatting is not simply “NeRF but faster.” It uses a different scene representation and rasterization-oriented rendering process. It can be highly effective for reconstructing and viewing captured scenes, but it still needs camera calibration, adequate viewpoints, optimization and careful handling of dynamic objects, reflective surfaces and unobserved regions.

## 13. Modern video research and models (2021–2026)

### 13.1 Why video requires a different model design

An image model receives one spatial observation. A video model receives a sequence of observations and must learn what changes, what remains stable, and how the two relate. A useful mental representation is a tensor with batch, channel, time, height and width dimensions: `B × C × T × H × W`. A video model must therefore handle spatial structure and temporal structure at once.

This creates problems that do not appear, or are less severe, in still-image recognition:

- **Temporal consistency:** the same object should not change identity, shape or colour without a reason from one frame to the next.
- **Motion understanding:** the system must distinguish an object moving from a camera moving, and must understand direction, speed and interaction.
- **Long-range dependencies:** an event near the end of a clip may depend on something shown minutes earlier.
- **Occlusion and reappearance:** an object may disappear behind another object and later return. A tracker or video segmenter must preserve its identity.
- **Causality:** a real-time system cannot use future frames that have not arrived. Offline models often can.
- **Compute and memory:** a one-minute video at 24 frames per second contains 1,440 frames. Feeding every pixel from every frame into full attention is usually prohibitively expensive.

Video models solve different slices of this problem. A video classifier predicts a label for a clip; an action-localisation model predicts when an action occurs; a tracker maintains object identities; a video-language model answers questions about content; and a video generator synthesises or edits frames. They should not be compared as though they perform the same task.

### 13.2 A chronological map of important video research

The table is a curated set of representative milestones, not an exhaustive list of every commercial checkpoint or paper. Some 2021 architectures are included as the immediate transition into the current five-year period; most of the major generative-video wave began in 2022.

| Year | Model or method | Area | Main contribution |
|---|---|---|---|
| 2021 | ViViT, TimeSformer, Video Swin Transformer | Video understanding | Adapted Transformers to spatial and temporal video tokens. |
| 2022 | Video Diffusion Models, Make-A-Video, Imagen Video | Video generation | Established diffusion as a practical route to text-conditioned video synthesis. |
| 2022 | VideoMAE, MViTv2, XMem, ActionFormer | Learning and perception | Self-supervised video pretraining, multiscale attention, long-term segmentation memory and temporal action localisation. |
| 2023 | VideoLDM, Stable Video Diffusion, AnimateDiff | Video generation | Reused image diffusion backbones and added temporal modelling; advanced image animation. |
| 2023 | VideoMAE V2, CoTracker, TAPIR, DEVA | Understanding and tracking | Scaled video pretraining and improved point tracking and open-world video segmentation. |
| 2024 | Lumiere, Sora, VideoPoet, Emu Video, CogVideoX, HunyuanVideo, Open-Sora | Video generation | Explored full space-time diffusion, diffusion transformers, autoregressive video tokens and large open models. |
| 2024 | VideoPrism, InternVideo2, VideoMamba, SAM 2, Cutie | Understanding and perception | Strong general-purpose video encoders, long-range sequence learning and promptable video segmentation. |
| 2025 | Wan 2.1/2.2, MAGI-1, Cosmos Predict/Transfer, LongVILA, StreamingVLM, Eagle 2.5 | Generation and long-video AI | More controllable generation, world modelling and long-context video understanding. |
| 2025 | V-JEPA 2, Qwen2.5-VL, SAM 3, MOTIP | Prediction and perception | Video-based physical reasoning, long-video QA, concept-level segmentation/tracking and learned identity association. |
| 2026 | Cosmos 3, SANA-Video 2.0, SANA-Streaming | World models and generation | Unified multimodal world modelling, efficient video diffusion and streaming video editing. |
| 2026 | FastGen, FastGen-PDD, Sol Video Inference Engine | Inference algorithms | Distillation and system-level acceleration for expensive video diffusion/flow models. |
| 2026 | Motive, HorizonRelight, Gen4U | Research methods | Motion-aware dataset attribution, consistent long-video relighting and reuse of video diffusion features for perception. |

### 13.3 Video Transformers: learning space and time together

#### ViViT (2021)

**ViViT — Video Vision Transformer** converts a video into spatiotemporal tokens and processes those tokens with Transformer layers. The central design question is how to control the very long token sequence produced by multiple frames. ViViT explores factorised variants that separate spatial and temporal attention, rather than always attending to every patch in every frame at once. It is a foundational video-Transformer paper because it shows how image-Transformer ideas can be extended to clips. It is primarily a video-classification architecture, not a video generator. [Paper](https://arxiv.org/abs/2103.15691).

#### TimeSformer (2021)

**TimeSformer** applies self-attention over frame patches and compares different ways of combining space and time. Its influential divided-attention design performs spatial attention and temporal attention separately within a block. This reduces the cost compared with unrestricted attention over every space-time token. It is useful for action recognition and clip classification, but the model does not automatically provide object tracks or pixel masks. [Paper](https://proceedings.mlr.press/v139/bertasius21a.html).

#### Video Swin Transformer (2021)

**Video Swin Transformer** adapts shifted-window attention to video. Instead of connecting all tokens globally in every layer, it performs local attention within windows and shifts the windows between layers so information can cross boundaries. The model gives a useful speed/accuracy trade-off for action recognition and other video tasks. [Paper](https://arxiv.org/abs/2106.13230).

#### MViTv2 (2022)

**Multiscale Vision Transformers v2** use a hierarchy of resolutions and pooled attention. Video recognition benefits because coarse representations capture broad scene context while finer representations preserve detail. MViTv2 is a versatile backbone evaluated on image classification, object detection and video recognition. It illustrates the value of multiscale feature hierarchies rather than applying a flat Transformer to every frame. [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Li_MViTv2_Improved_Multiscale_Vision_Transformers_for_Classification_and_Detection_CVPR_2022_paper.html).

### 13.4 Self-supervised video learning and video foundation encoders

A supervised model needs labels such as “running,” “falling” or “opening a door.” Labelled video is expensive because annotators must identify both content and timing. Self-supervised learning reduces this dependence by creating a training objective from the video itself.

#### VideoMAE (2022)

**VideoMAE** masks a large fraction of the video tokens and trains the encoder-decoder system to reconstruct the missing content. Its key observation is that nearby video frames are highly redundant. The method can therefore mask an unusually high proportion of tube-shaped spatiotemporal patches while still learning useful representations. A tube mask hides the same spatial patch across a run of frames, forcing the model to learn temporal structure instead of simply copying adjacent pixels. VideoMAE is a pretraining method; the learned encoder can later be fine-tuned for action recognition or other video tasks. [Paper](https://arxiv.org/abs/2203.12602).

#### VideoMAE V2 (2023)

**VideoMAE V2** adds dual masking: the encoder and decoder both operate on reduced token sets. This lowers pretraining cost and makes billion-parameter video encoders more feasible. The important research contribution is not just a bigger model; it is a training recipe that makes scaling video self-supervision more efficient. [Paper](https://arxiv.org/abs/2303.16727).

#### InternVideo and InternVideo2 (2022–2024)

**InternVideo** is a family of video foundation models. InternVideo2 combines masked video modelling, video-text contrastive learning and next-token prediction in a progressive training scheme. These objectives encourage the model to learn visual motion, align video with language, and support video-centric dialogue. It is a general video representation and multimodal learning family rather than one single task-specific detector. [InternVideo2 paper](https://arxiv.org/abs/2403.15377).

#### VideoPrism (2024)

**VideoPrism** is a general-purpose visual encoder trained on large collections of video and text. Its pretraining uses global-local distillation and token shuffling to learn useful video representations while exploiting noisy text associated with online videos. It is designed to transfer to many video-understanding tasks with a frozen encoder, so it can reduce the need to fine-tune a separate backbone for every dataset. [Paper](https://proceedings.mlr.press/v235/zhao24f.html).

#### VideoMamba (2024)

**VideoMamba** adapts selective state-space modelling to video. Transformer attention can be expensive for long token sequences; Mamba-style state-space layers aim for linear scaling with sequence length. VideoMamba designs spatiotemporal scanning so the model can represent spatial structure and temporal order more efficiently. It is a video-understanding architecture, not a generative diffusion model. [Paper](https://arxiv.org/abs/2403.06977).

#### V-JEPA and V-JEPA 2 (2024–2025)

**JEPA — Joint-Embedding Predictive Architecture** learns by predicting representations of missing or future content in an embedding space rather than reconstructing every pixel. V-JEPA applies this idea to video. V-JEPA 2 scales self-supervised learning on large image/video collections and adds action-conditioned prediction and planning experiments for physical-world interaction. The distinction matters: a JEPA model is trained to predict useful latent representations, not necessarily to generate a photorealistic video. It is a world-modeling and representation-learning direction. [V-JEPA 2 research](https://ai.meta.com/research/publications/v-jepa-2-self-supervised-video-models-enable-understanding-prediction-and-planning/).

### 13.5 Video perception: detection, tracking, segmentation and motion

Many real applications need structured outputs from video rather than a natural-language summary. A surveillance system may need a bounding box for each person, a stable identity across frames, and a mask for each person. These are separate subtasks.

#### Optical flow: FlowFormer and SEA-RAFT

**Optical flow** estimates a 2D displacement vector for pixels or image locations between consecutive frames. It helps estimate apparent motion, camera movement and object motion. It is not the same as object tracking: flow estimates local displacement, while a tracker maintains object identity over time.

**FlowFormer (2022)** uses a Transformer-based cost-volume encoder to reason about correspondences between frames. The work also had NVIDIA AI Technology Center co-authors, making it an earlier NVIDIA-associated video algorithm. **SEA-RAFT (2024)** revisits RAFT with a different loss, direct initial-flow regression and rigid-motion pretraining to improve accuracy and efficiency. Flow is useful for motion compensation, video interpolation, tracking support and temporal consistency checks. [FlowFormer paper](https://arxiv.org/abs/2203.16194) · [SEA-RAFT paper](https://arxiv.org/abs/2405.14793).

#### XMem (2022)

**XMem** is a long-term video object segmentation model. It uses a memory system inspired by human memory: rapidly updated sensory memory, high-resolution working memory and compact long-term memory. This helps it propagate an object's mask through long videos without allowing memory to grow without limit. The method is important when an object disappears, reappears or changes appearance over time. [Paper](https://arxiv.org/abs/2207.07115).

#### DEVA (2023)

**DEVA — Decoupled Video Segmentation** separates image-level segmentation from temporal propagation. A promptable or task-specific image segmenter identifies objects in selected frames; a temporal module propagates and merges hypotheses across time. The advantage is modularity: a new image segmenter can be paired with the temporal propagation component without training a complete video segmentation model from scratch. [Paper](https://arxiv.org/abs/2309.03903).

#### CoTracker (2023) and TAPIR (2023)

**CoTracker** tracks many queried points jointly across a video. Joint reasoning helps because the motion of points is often correlated; it can also improve robustness under occlusion. **TAPIR — Tracking Any Point with per-frame Initialization and temporal Refinement** matches a queried point to candidate locations in each frame, then refines the trajectory over time. These systems track points on surfaces, not semantic object IDs. They are useful for camera-motion analysis, object deformation, robotics and motion measurement. [CoTracker](https://arxiv.org/abs/2307.07635) · [TAPIR](https://deepmind.google/research/publications/26336/).

#### Cutie (2024)

**Cutie** improves video object segmentation with object-level memory reading. Earlier pixel-memory approaches can be distracted by similar-looking regions. Cutie adds object queries that represent the target at a higher semantic level, then interacts with dense pixel features to produce accurate masks. This helps maintain object identity in cluttered scenes. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.html).

#### SAM 2 (2024)

**Segment Anything Model 2 (SAM 2)** extends promptable segmentation from images to video. It uses a transformer with streaming memory to propagate prompt-defined object masks across frames. A user can prompt with points or boxes, and the model attempts to keep the selected object segmented as the video continues. Its strength is flexible interaction and broad segmentation; it is not a drop-in replacement for a specialised high-throughput detector or an identity tracker for every multi-object tracking problem. [Meta research page](https://ai.meta.com/research/publications/sam-2-segment-anything-in-images-and-videos/).

#### SAM 3 (2025)

**SAM 3** moves toward concept-level segmentation. Instead of requiring only a point or box prompt, it can detect, segment and track instances matching a text concept or image exemplar. Its design combines an image-level detector with memory-based video tracking. It is useful for finding every instance of a named concept across images and video, not simply propagating one manually selected mask. [Meta research page](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/).

#### MOTIP (2025)

**MOTIP — Multiple Object Tracking as ID Prediction** reframes data association as predicting identities for current detections, rather than relying only on hand-designed matching costs and motion assumptions. It represents a move toward learned identity association. For comparison, SORT, DeepSORT and ByteTrack remain important practical baselines: SORT uses Kalman filtering and assignment; DeepSORT adds appearance embeddings; ByteTrack associates low-confidence detections to recover objects that might otherwise be lost. [MOTIP paper](https://ieeexplore.ieee.org/document/11094196/).

### 13.6 Temporal action understanding and localisation

Video understanding has at least two distinct outputs. **Action recognition** assigns a label to a clip or sampled segment. **Temporal action localisation** identifies the start and end times of each action in a longer untrimmed video.

**ActionFormer (2022)** is a Transformer-based temporal action localisation model. It uses multiscale temporal features and local self-attention to classify moments and predict action boundaries without relying on fixed proposal windows. It is relevant to sports analytics, industrial safety, activity monitoring and indexing long recordings. [Paper](https://arxiv.org/abs/2202.07925).

A production video pipeline may combine action localisation with object detection and tracking. For example, a system could detect people, track identities, estimate poses, and then classify a sequence of tracked poses as a fall. Action recognition alone may say “fall” but cannot necessarily identify which person fell or where the person was located.

### 13.7 Video-language models and long-video understanding

A video-language model (Video-LMM or video VLM) combines visual frame representations with a language model. It can answer questions such as “When does the red car enter?”, “What changes after the person opens the door?” or “Summarise the last ten minutes.” These systems are different from video classifiers: they can produce flexible language, but their answers must still be grounded in the actual frames and timestamps.

#### VideoPoet (2024)

**VideoPoet** is an autoregressive decoder-only Transformer trained on multimodal sequences that include images, video, text and audio. It approaches video generation as sequence modelling, rather than using a standard diffusion denoiser. The same family of models can be adapted to multiple conditioning and generation tasks. [ICML paper](https://proceedings.mlr.press/v235/kondratyuk24a.html).

#### InternVideo2 (2024) and VideoPrism (2024)

These encoders support the perception side of multimodal systems. They provide video features that can be aligned with text or used by downstream QA and retrieval heads. They should be distinguished from a complete assistant: a video encoder is one component, not necessarily the full language model and reasoning pipeline.

#### DiffusionRenderer (CVPR 2025)

**DiffusionRenderer** uses video diffusion priors for neural inverse and forward rendering. Given real-world video, its inverse-rendering model estimates per-pixel scene attributes such as geometry and material buffers; its forward-rendering model uses those buffers and lighting conditions to create photorealistic renderings. Applications include relighting, material editing, and inserting objects into captured scenes. It is not a general text-to-video generator: it is a video-conditioned rendering and editing framework built on video diffusion. [NVIDIA Research project](https://research.nvidia.com/labs/toronto-ai/DiffusionRenderer/) · [CVPR 2025 paper](https://arxiv.org/abs/2501.18590).

#### LongVILA (2024–2025)

**LongVILA** is an NVIDIA-associated research system for long-context visual-language learning. It expands the frame context available to VILA and co-designs training with multimodal sequence parallelism. The research targets videos far longer than the handful of frames often passed to earlier VLMs. The main contribution is not merely a larger prompt window; it combines model adaptation and distributed systems techniques to make long-video training and inference feasible. [NVIDIA Research](https://research.nvidia.com/labs/eai/publication/longvila/).

#### Qwen2.5-VL (2025)

**Qwen2.5-VL** includes long-video comprehension and temporal localisation. Its training uses dynamic frame rates and time encoding so it can associate an answer with a point or segment in a long video. It is a practical example of a general VLM being extended to video, OCR-like visual reading, spatial reasoning and timestamp-aware QA. [Official release](https://qwenlm.github.io/blog/qwen2.5-vl/).

#### Eagle 2.5 (2025)

**Eagle 2.5** is a long-context VLM with research contributions from NVIDIA authors. The project addresses long video and high-resolution image understanding and introduces a video dataset with story-level and clip-level annotations. It is an example of research that combines model architecture, sampling strategy and data design; increasing the token limit alone is not enough for reliable long-video comprehension. [NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/833295cb9278a3ba973842a94ea68e3c-Abstract-Conference.html).

#### StreamingVLM (2025 preprint; ICLR 2026)

**StreamingVLM** targets continuous video streams rather than a pre-recorded short clip. It uses a compact key-value cache with attention sinks, a short recent visual context and a longer text context. Its training procedure is designed to match the streaming inference pattern. This is important for cameras, robots and live assistants because the model must maintain useful context without storing every frame forever. [NVIDIA Efficient AI research](https://research.nvidia.com/labs/eai/publication/streamingvlm/) · [ICLR 2026 paper](https://openreview.net/pdf/9fc4fe0ddb6a5275318a7e2fdfff43f16fddb7a1.pdf).

### 13.8 Video diffusion: how the generator works

A video diffusion model learns to reverse a gradual noising process. During training, a clean video or compressed video latent is corrupted with noise. The model learns to predict the noise, a velocity, or another parameterisation that allows the sample to be denoised. At generation time, it starts from noise and applies a sequence of denoising steps until a video is produced.

The key difference from image diffusion is that the model must denoise **space and time together**. If each frame is generated independently, frames may flicker, objects may change identity, and motion may be implausible. A video model therefore needs temporal layers, temporal attention, 3D convolutions, a shared latent representation, or another mechanism for communication between frames.

#### Main video-generation architecture families

1. **3D U-Net / space-time convolution:** convolutions operate across time, height and width. They model local motion well but may be expensive for long clips.
2. **Factorised spatial-temporal attention:** spatial and temporal attention are separated or arranged in stages. This reduces cost while allowing frames to communicate.
3. **Latent video diffusion:** a video autoencoder compresses frames into a smaller spatiotemporal latent grid. Diffusion runs in latent space, reducing compute and memory. A decoder converts the final latent back to pixels.
4. **Diffusion Transformer (DiT):** video latents are patchified into tokens and denoised by Transformer blocks. It scales well with model and data size but attention cost can become a bottleneck as video duration and resolution grow.
5. **Autoregressive video-token generation:** a model predicts video tokens or chunks in sequence, similar to a language model predicting text tokens. Causal designs naturally support streaming, but errors can accumulate over long generated sequences.
6. **Flow matching and rectified flow:** instead of only describing generation as a discrete noise-removal chain, the model learns a vector field that transports noise toward data. This can provide flexible training and sampling paths and is used in recent image/video generators.
7. **Consistency and distribution distillation:** a large slow teacher is distilled into a model that needs fewer denoising evaluations. The goal is to reduce latency while preserving motion, diversity and prompt alignment.

A useful abstraction for a latent video diffusion pipeline is:

`video frames → 3D/temporal VAE encoder → spatiotemporal latent tokens → diffusion/flow Transformer → denoised latent video → VAE decoder → video frames`

The VAE compression ratio is a major design choice. Aggressive compression reduces the token count, but can discard fine texture or small motion. Lower compression preserves detail but makes training and inference more expensive.

### 13.9 Generative video models: major milestones

#### Video Diffusion Models (2022)

The paper **Video Diffusion Models** extends diffusion from images to video. It demonstrates that image and video data can be trained jointly and introduces a temporal extension strategy for higher-resolution and longer video synthesis. The paper is an early technical foundation for the modern diffusion-video era. [Paper](https://arxiv.org/abs/2204.03458).

#### Make-A-Video and Imagen Video (2022)

**Make-A-Video** uses paired text-image data to learn visual concepts and unlabelled video data to learn motion. This was important because high-quality text-video pairs were scarce. [Meta announcement](https://ai.meta.com/blog/generative-ai-text-to-video/).

**Imagen Video** uses a cascade of text-conditioned video diffusion and spatial/temporal super-resolution models. The cascade first generates a lower-resolution video and then increases detail and frame quality. It demonstrated how spatial and temporal upsampling could be combined in a generation pipeline. [Paper](https://arxiv.org/abs/2210.02303).

#### VideoLDM / Align Your Latents (2023) — NVIDIA-associated research

**VideoLDM** adapts image latent diffusion to video. The research begins with an image latent diffusion model, introduces temporal structure into the latent space, then fine-tunes on video sequences. The result demonstrates high-resolution video synthesis and video super-resolution while reusing image-model knowledge. This is one of the important NVIDIA-associated contributions to latent video diffusion. [NVIDIA Research project](https://research.nvidia.com/labs/toronto-ai/VideoLDM/) · [paper](https://arxiv.org/abs/2304.08818).

#### Stable Video Diffusion (2023)

**Stable Video Diffusion (SVD)** is a latent video diffusion model trained through staged data and training processes: image pretraining, video pretraining and high-quality video fine-tuning. The model helped establish image-to-video generation as an accessible research direction and showed how motion priors learned from video can support downstream tasks. [Paper](https://arxiv.org/abs/2311.15127).

#### AnimateDiff (2023 preprint; ICLR 2024)

**AnimateDiff** adds a reusable motion module to a compatible text-to-image diffusion model. The image model provides appearance and style; the motion module learns temporal dynamics from videos. This enables community image models to produce animation without retraining every personalised image model from scratch. Its strength is modularity; limitations include temporal drift, motion complexity and dependence on the underlying image model. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/94894cf9bab20c00f6eaaff3b7f2be70-Abstract-Conference.html).

#### Lumiere (2024)

**Lumiere** introduces a Space-Time U-Net that generates the video duration in one model pass rather than first generating distant keyframes and then filling gaps with separate temporal stages. The design aims to improve global temporal consistency. It also explores video editing tasks such as inpainting and stylisation. [Paper](https://arxiv.org/abs/2401.12945).

#### Sora (2024)

**Sora** uses a Transformer over spacetime patches of compressed video and image latents. It treats variable-duration, resolution and aspect-ratio visual content within a unified representation. The public technical report frames large-scale video generation as a potential route toward world simulation, but it does not publish full implementation details. Therefore, it should be discussed as a demonstrated system and technical direction, not as a fully reproducible open architecture. [OpenAI technical report](https://openai.com/index/video-generation-models-as-world-simulators/).

#### Emu Video (2023 research; public paper 2024)

**Emu Video** factorises generation into two steps: generate an image from text, then generate a video conditioned on that image and the text. The first stage anchors appearance; the second learns motion. This makes it a useful reference for image-conditioned video generation. [Meta research page](https://ai.meta.com/research/publications/factorizing-text-to-video-generation-by-explicit-image-conditioning/).

#### VideoPoet (2024)

**VideoPoet** models multimodal video generation with a decoder-only autoregressive Transformer. It processes text, images, videos and audio as token sequences and can be adapted to different conditioning tasks. It is an important contrast to diffusion models: sequence prediction can generate video without using a conventional iterative diffusion denoiser. [ICML paper](https://proceedings.mlr.press/v235/kondratyuk24a.html).

#### CogVideoX (2024 preprint; ICLR 2025)

**CogVideoX** is a large text-to-video Diffusion Transformer. Its design includes a 3D VAE that compresses video in both spatial and temporal dimensions, and an expert Transformer that improves text-video fusion. Progressive training and multi-resolution frame packing help support longer and more coherent clips. [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ce31378e9f41d8907e97dab172b6c559-Abstract-Conference.html).

#### Open-Sora and Open-Sora Plan (2024 onward)

**Open-Sora** is an open-source attempt to reproduce and democratise high-quality video generation. Its Spatial-Temporal Diffusion Transformer (STDiT) separates spatial and temporal attention, and it uses a compressed 3D autoencoder to reduce video token cost. [Paper](https://arxiv.org/abs/2412.20404).

**Open-Sora Plan** is a separate open-source effort with its own Wavelet-Flow VAE, denoiser and condition controllers. It is not simply another name for Open-Sora. [Paper](https://arxiv.org/abs/2412.00131).

#### HunyuanVideo (2024)

**HunyuanVideo** is a large open video-generation foundation model. Its technical report describes a framework built around large-scale data curation, a 3D VAE, Transformer-based generation and infrastructure for large-scale training and inference. It is significant because it made a large video foundation model and its surrounding pipeline available for public research and adaptation. [Paper](https://arxiv.org/abs/2412.03603).

#### LTX-Video (2024 preprint; public release 2025)

**LTX-Video** is a latent video diffusion Transformer designed around efficient spatiotemporal compression. Its Video-VAE and denoising Transformer are co-designed; the model aims to reduce the cost of full space-time attention while preserving video detail. It is a useful case study in designing a video codec/latent representation around the denoiser rather than treating the VAE as an unrelated preprocessing step. [Paper](https://arxiv.org/abs/2501.00103).

#### MAGI-1 (2025; MAGI-1.1 released 2026)

**MAGI-1** is an autoregressive video world model that predicts fixed-length video chunks. It denoises chunks with a causal temporal structure, enabling streaming generation and chunk-wise control. This is different from generating all frames simultaneously: each new chunk is conditioned on previous context. The project announced MAGI-1.1 model weights in June 2026. [Paper](https://arxiv.org/abs/2505.13211) · [project and release notes](https://github.com/SandAI-org/MAGI-1).

#### Wan 2.1 and Wan 2.2 (2025)

**Wan 2.1** is an open suite of video foundation models based on the Diffusion Transformer paradigm. It supports text-to-video, image-to-video, video editing and related tasks. Its technical report discusses video VAE design, data curation and scaling. [Paper](https://arxiv.org/abs/2503.20314).

**Wan 2.2** adds a Mixture-of-Experts design in which different experts specialise in high-noise and low-noise parts of the denoising trajectory. The intent is to increase total model capacity without activating every expert at every denoising step. This is a diffusion-specific use of MoE; it is not the same as routing language tokens among experts in a conventional LLM. [Official repository](https://github.com/Wan-Video/Wan2.2).

### 13.10 NVIDIA research: video models, algorithms and systems (2023–2026)

NVIDIA's contribution is broader than GPU libraries. Research from NVIDIA labs and collaborators spans latent video diffusion, world models, long-video understanding, streaming generation, temporal data attribution and inference acceleration. The work below is selected because it has a direct connection to video or to the deployment of video foundation models.

**Quick index of NVIDIA and NVIDIA-associated video research:** FlowFormer (optical flow, 2022); VideoLDM (latent video diffusion, 2023); LongVILA and StreamingVLM (long/continuous video understanding, 2024–2026); Cosmos Predict/Transfer and Cosmos 3 (world models and synthetic video, 2025–2026); DiffusionRenderer and HorizonRelight (video relighting/rendering, 2025–2026); FastGen and FastGen-PDD (diffusion acceleration, 2026); Motive (motion-focused training-data attribution, 2026); SANA-Streaming and SANA-Video 2.0 (streaming editing and efficient video DiTs, 2026); Sol Video Inference Engine (deployment acceleration, 2026). Some entries are collaborative research projects rather than models developed by NVIDIA alone.

#### VideoLDM / Align Your Latents (CVPR 2023)

This is an NVIDIA-associated latent video diffusion project. It demonstrates a practical route from a pretrained image diffusion model to video generation by adding and training temporal components in latent space. It is an important historical contribution to the modern text-to-video pipeline. [Research page](https://research.nvidia.com/labs/toronto-ai/VideoLDM/).

#### Cosmos 1.0 (announced January 2025)

**NVIDIA Cosmos** is a family of world foundation models aimed at Physical AI: robotics, autonomous vehicles and other systems that must perceive and act in the physical world. Its diffusion models generate videos and future world states from text, images or video. The idea is not only to produce attractive clips; it is to generate synthetic scenarios that can help train and test embodied systems. A world model attempts to represent how a scene may evolve, though generated plausibility is not proof of exact physical correctness. [NVIDIA announcement](https://blogs.nvidia.com/blog/cosmos-world-foundation-models/) · [model collection](https://huggingface.co/nvidia/Cosmos-1.0-Diffusion-7B-Text2World).

#### Cosmos Predict-2 and Cosmos Transfer (2025)

**Cosmos Predict-2** focuses on predicting future world states and generating synthetic data for physical AI. **Cosmos Transfer** takes structured controls such as maps, depth or other scene signals and generates corresponding video, enabling more controlled synthetic driving or robotics data. Their value is controllability and task-specific synthetic data, not simply text-prompt aesthetics. [NVIDIA Predict-2 overview](https://developer.nvidia.com/blog/develop-custom-physical-ai-foundation-models-with-nvidia-cosmos-predict-2/) · [Cosmos AV tools](https://developer.nvidia.com/blog/simplify-end-to-end-autonomous-vehicle-development-with-new-nvidia-cosmos-world-foundation-models/).

#### Cosmos Transfer 2.5 and Predict 2.5 (2025)

The 2.5 versions continue the Cosmos world-model line. The model cards describe a latent-space Diffusion Transformer with self-attention, cross-attention, feed-forward layers and time-conditioned normalisation. Input image/video latents can be included as temporal context for generating future frames. These designs are relevant to conditional video prediction and synthetic data generation. [Transfer 2.5 model card](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B) · [Predict 2.5 model card](https://huggingface.co/nvidia/Cosmos-Predict2.5-14B).

#### DiffusionRenderer (CVPR 2025)

**DiffusionRenderer** uses video diffusion priors for neural inverse and forward rendering. Given real-world video, its inverse-rendering model estimates per-pixel scene attributes such as geometry and material buffers; its forward-rendering model uses those buffers and lighting conditions to create photorealistic renderings. Applications include relighting, material editing, and inserting objects into captured scenes. It is not a general text-to-video generator: it is a video-conditioned rendering and editing framework built on video diffusion. [NVIDIA Research project](https://research.nvidia.com/labs/toronto-ai/DiffusionRenderer/) · [CVPR 2025 paper](https://arxiv.org/abs/2501.18590).

#### LongVILA (2024–2025)

LongVILA is an NVIDIA-associated long-context VLM. It extends a visual-language model to many more video frames and uses multimodal sequence parallelism to manage the training and inference costs. This is a video-understanding model family, not a video generator. [NVIDIA Research](https://research.nvidia.com/publication/2025-04_longvila-scaling-long-context-visual-language-models-long-videos).

#### StreamingVLM (2025 preprint; ICLR 2026)

StreamingVLM addresses an always-on camera or live-stream scenario. It maintains compact attention state and trains the model to match streaming inference, avoiding the cost of reprocessing the entire video history for every new frame. It is one of NVIDIA's clearest contributions to continuous real-time video understanding. [Research page](https://research.nvidia.com/labs/eai/publication/streamingvlm/).

#### Eagle 2.5 (2025)

Eagle 2.5 is a long-context VLM whose paper includes NVIDIA researchers. It targets long-video comprehension and high-resolution visual input and introduces the Eagle-Video-110K dataset. It belongs in the NVIDIA-associated research list, but it should not be confused with an NVIDIA-only model line. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/833295cb9278a3ba973842a94ea68e3c-Abstract-Conference.html).

#### FastGen (January 2026)

**NVIDIA FastGen** is an open-source library and set of distillation methods, not a new base video architecture. It unifies techniques for converting slow multi-step diffusion models into one-step or few-step generators. NVIDIA reported applying DMD2 to distil a 14B Wan 2.1 text-to-video model into a two-step generator. The research problem is sampling cost: a powerful model may be too slow for interactive use, so distillation tries to transfer its behaviour to a smaller number of denoising evaluations. [NVIDIA technical blog, 27 January 2026](https://developer.nvidia.com/blog/accelerating-diffusion-models-with-an-open-plug-and-play-offering).

#### Motive: Motion Attribution for Video Generation (January 2026)

**Motive** is a data-attribution framework for video-generation training. It estimates which training clips influence generated motion, rather than only which clips influence static appearance. The method uses motion-weighted loss masks and gradient-based attribution to help curate fine-tuning data. Its contribution is about understanding and improving training data, not a standalone text-to-video model. [NVIDIA Research, 13 January 2026](https://research.nvidia.com/publication/2026-01_motion-attribution-video-generation).

#### SANA-Streaming (May 2026)

**SANA-Streaming** is a streaming video-to-video editing system. It combines gated linear/state-space-style blocks with selected softmax attention layers, performs chunk-wise causal editing, and uses cycle-reverse regularisation to preserve semantics and motion. NVIDIA's project page reports real-time 1280×704 editing at 24 end-to-end frames per second on an RTX 5090 in its tested configuration. The important research lesson is that temporal continuity and fast inference require co-design of the model, training objective, kernels and hardware path. These reported speeds are benchmark-specific, not a guarantee for every input or deployment. [NVIDIA research page](https://research.nvidia.com/labs/eai/publication/sana-streaming/) · [paper](https://arxiv.org/abs/2605.30409).

#### SANA-Video 2.0 (July 2026; ICLR 2027 acceptance announced)

**SANA-Video 2.0** is a video Diffusion Transformer that combines linear attention with periodic softmax-attention anchors. Pure full attention becomes expensive as video token counts rise; pure linear attention can lose some expressive token interactions. The hybrid design attempts to balance long-sequence efficiency with richer interactions. The July 2026 preprint reports 5B and 14B model scales; the official project documentation notes a 5B preview release and says the paper was accepted to ICLR 2027. [NVIDIA research page](https://research.nvidia.com/labs/eai/publication/sana-video-2.0/) · [project documentation](https://nvlabs.github.io/Sana/docs/sana_video2/).

#### Sol Video Inference Engine (June 2026)

**Sol Video Inference Engine** is a system-level acceleration framework for video diffusion. It combines model-specific optimisation techniques such as caching, sparse attention, token pruning, quantisation and kernel fusion. It is designed to choose an acceleration stack for a particular model, hardware platform and serving configuration. It is not a training architecture; it is an inference and deployment framework. [NVIDIA Research](https://research.nvidia.com/labs/eai/publication/sol-engine/).

#### FastGen-PDD (July 2026)

**Parallel Decoding Distillation (PDD)** predicts multiple denoising steps per network evaluation. It is intended to distil diffusion and flow-matching models into fast few-step generators while avoiding some optimisation difficulties associated with other distillation objectives. The NVIDIA Research page reports experiments on LTX-2.3 and Wan 14B video generation models. [NVIDIA Research, 28 July 2026](https://research.nvidia.com/publication/2026-07_fastgen-pdd-parallel-decoding-distillation-image-and-video-generation).

#### Cosmos 3 (announced May 2026; technical report June 2026)

**Cosmos 3** is an omnimodal world-model family. Its Mixture-of-Transformers architecture combines an autoregressive Transformer for discrete token generation and reasoning with a diffusion Transformer for continuous modalities such as images, video, audio and action sequences. The family aims to connect video generation, world simulation and action prediction in a single framework for Physical AI. The research report describes Edge, Nano and Super scales; the largest Super variant is 64B. This is one of the most important NVIDIA 2026 directions for video because it treats video as part of a multimodal world model rather than an isolated creative output. [NVIDIA technical report](https://arxiv.org/abs/2606.02800) · [NVIDIA announcement](https://nvidianews.nvidia.com/news/nvidia-launches-cosmos-3-the-open-frontier-foundation-model-for-physical-ai) · [official model documentation](https://github.com/NVIDIA/Cosmos).

#### HorizonRelight (August 2026)

**HorizonRelight** applies diffusion Transformers to consistent relighting of long videos. A common failure in long-video processing is a visible discontinuity where one chunk ends and the next begins. HorizonRelight propagates target-domain latent context across chunk boundaries and uses masked self-conditioning to reduce these seams. It is a video-to-video editing/re-rendering method, not a general-purpose text-to-video generator. [NVIDIA Research, 14 August 2026](https://research.nvidia.com/publication/2026-08_horizonrelight-relighting-long-horizon-videos-consistently-diffusion).

### 13.11 World models: generation is not the same as physical prediction

A text-to-video model learns to produce a plausible continuation of training videos. A **world model** aims to represent how the environment evolves, potentially conditioned on an action. The distinction matters in robotics and autonomous driving. A visually convincing video can still violate object permanence, collision dynamics, timing or geometry. A physical-AI system needs tests for causal and geometric consistency, not only aesthetic quality.

Cosmos and V-JEPA 2 represent two complementary directions. Cosmos uses generative video/world-state modelling to produce possible future observations and synthetic scenarios. V-JEPA 2 predicts latent representations and explores action-conditioned planning. One synthesises observable content; the other learns predictive abstract state. They can be evaluated on overlapping physical reasoning goals, but their training objectives and outputs differ.

### 13.12 Dynamic 3D from video: NeRF, Gaussian Splatting and 4D methods

A conventional video model generates or analyses 2D frames. A dynamic 3D method tries to recover a scene representation that can be rendered from new viewpoints and, in some cases, at new timestamps.

- **COLMAP / Structure-from-Motion:** estimates camera poses and sparse/dense scene geometry from overlapping images. It is commonly part of the reconstruction pipeline, not a generative video model.
- **NeRF:** represents a scene with a neural radiance field and renders images by sampling rays through the field. Static NeRF is not inherently a video model; dynamic variants add time or deformation.
- **3D Gaussian Splatting:** represents a scene with explicit 3D Gaussian primitives and renders them efficiently. It is a representation and rendering method, not a diffusion architecture.
- **4D Gaussian Splatting:** adds time to the scene representation so dynamic appearance and geometry can be reconstructed from video. It can generate novel views at different timestamps. [ICLR 2024 paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/26230ff5299de0929d03ed3576c3bbf9-Abstract-Conference.html).

These methods matter for video because they support camera re-rendering, view synthesis, virtual production, scene reconstruction and dynamic digital twins. They require reliable camera calibration, sufficient visual coverage and careful handling of reflective or rapidly moving objects.

### 13.13 How to choose a video model by task

| Requirement | Model families to investigate | Primary metric or failure to inspect |
|---|---|---|
| Clip-level action label | Video Swin, TimeSformer, ViViT, VideoMAE-pretrained encoder, InternVideo2 | Top-1/top-5 accuracy; confusion between similar actions. |
| Find the time interval of an action | ActionFormer and temporal action-localisation models | Temporal mAP at multiple tIoU thresholds; boundary precision. |
| Detect objects in each frame | YOLO, RT-DETR, Faster R-CNN, modern open-vocabulary detectors | mAP, recall, small-object recall, per-frame latency. |
| Maintain object identities | SORT, DeepSORT, ByteTrack, OC-SORT, MOTIP | IDF1, HOTA, ID switches, fragmentation. |
| Segment a selected object through video | XMem, DEVA, Cutie, SAM 2 | Region/J&F quality, drift, reappearance and memory growth. |
| Track arbitrary points | TAPIR, CoTracker | Track accuracy, occlusion recovery, point survival. |
| Estimate pixel motion | FlowFormer, SEA-RAFT | Endpoint error, outlier rate, cross-domain generalisation. |
| Ask questions about long recordings | LongVILA, StreamingVLM, Qwen2.5-VL, Eagle 2.5, InternVideo2-based systems | Answer accuracy, timestamp accuracy, hallucinations and context retention. |
| Generate a new video from text | Video diffusion / DiT families such as SVD, CogVideoX, Wan, HunyuanVideo, Cosmos | Prompt alignment, temporal consistency, motion quality, diversity and latency. |
| Animate a still image | SVD, AnimateDiff, image-to-video variants of Wan/Cosmos | Identity preservation, camera control, motion plausibility. |
| Edit an existing video | Video-to-video diffusion, SANA-Streaming, relighting and inpainting systems | Source-motion preservation, edit locality, flicker and boundary seams. |
| Predict physical future states | Cosmos world models, V-JEPA 2 and action-conditioned world models | Physical plausibility, state prediction error and action-conditioned success. |
| Reconstruct dynamic 3D | COLMAP + dynamic NeRF/4D Gaussian Splatting | Novel-view quality, geometry, temporal stability and render speed. |

### 13.14 Evaluation: do not reduce video quality to one score

A model can achieve high image quality while producing poor motion. It can also create smooth motion while violating the text prompt. Evaluate separate dimensions:

- **Visual fidelity:** sharpness, texture, colour and absence of severe artefacts.
- **Temporal consistency:** stable identity, shape, clothing, object count and background across frames.
- **Motion quality:** smoothness, plausible acceleration, contact, direction and action completion.
- **Semantic alignment:** whether the generated or understood video matches the prompt, label or question.
- **Temporal grounding:** whether the system identifies the correct time interval, not just the correct event.
- **Physical plausibility:** object permanence, collision, gravity, occlusion and action consequences.
- **Efficiency:** latency, frames per second, peak VRAM, model size, context length and cost per generated second.

For task-specific evaluation, common metrics include Top-1 accuracy for action recognition, temporal mAP for action localisation, HOTA/IDF1 for tracking, region accuracy and boundary quality for segmentation, endpoint error for optical flow, and FVD or VBench-style metrics for generated video. Automated metrics are imperfect; human review remains important, particularly for motion and physical consistency.

A credible benchmark report should state frame sampling policy, clip length, frame rate, resolution, prompt protocol, hardware, precision, warm-up, batch size and whether the model sees future frames. Two papers may report different scores because they evaluate different input conditions.

### 13.15 Practical learning order for video computer vision

A sensible study path is:

1. **Video fundamentals:** frames, frame rate, codecs, sampling, optical flow, camera motion and spatiotemporal tensors.
2. **Video recognition:** reproduce a small VideoMAE or TimeSformer experiment on a compact action dataset.
3. **Tracking and segmentation:** combine a frame detector with ByteTrack, then test SAM 2 or XMem for masks.
4. **Video-language understanding:** build timestamped frame sampling, captions and question answering; evaluate answers against annotated intervals.
5. **Video generation:** understand DDPM/DDIM, latent diffusion, 3D VAEs and DiT before attempting a large video model.
6. **Efficiency:** profile token counts, attention memory, VAE compression, caching and few-step distillation.
7. **World modelling:** only then study action-conditioned future prediction and physical-AI benchmarks.

For a practical project, do not start by training a 10B-parameter video generator. Start with a well-defined task such as detecting and tracking vehicles, recognising unsafe actions, summarising a recorded process with timestamps, or generating short controlled image-to-video clips using pretrained weights. Measure whether the system solves the real task before scaling the model.

### 13.16 Research cautions and scope notes

- A paper's arXiv date, conference date and model release date can differ. The year shown in the main text is the first public research milestone unless otherwise stated.
- Several 2026 works listed here were preprints or project releases by the research cut-off of 22 December 2026. Preprint claims and author-reported speed measurements should be treated as research results until independently reproduced.
- A model family can have many checkpoints, sizes and licences. Verify the current model card, weights, commercial terms and hardware requirements before deployment.
- NVIDIA may be an author affiliation, research host, hardware platform or open-model publisher. These are not equivalent. The NVIDIA section distinguishes direct NVIDIA Research projects from collaborative papers and from models merely benchmarked on NVIDIA GPUs.
- Open model weights do not automatically mean unrestricted commercial use. Read each licence and dataset terms.
- “Real-time” is configuration-dependent. A paper's frames-per-second figure depends on resolution, number of frames, GPU, precision, batching, preprocessing and whether video decoding/encoding is included.

## 14. How the families fit together in a real system

A production computer-vision system is usually a pipeline or a collection of models rather than one architecture. A traffic-monitoring application might use a YOLO or RT-DETR detector on each frame, ByteTrack to link vehicles, OCR to read license plates, a pose or keypoint model for pedestrian behavior, and an event-classification model to interpret actions.

The choice of architecture should follow the required output.

### Practical selection matrix

| Requirement | Relevant families | What must be measured |
| --- | --- | --- |
| Image-level category | ResNet, EfficientNet, MobileNet, ViT | Top-1 accuracy, calibration, latency, model size, domain shift. |
| Object boxes | YOLO, Faster R-CNN, RetinaNet, DETR, RT-DETR | mAP, small-object AP, recall, end-to-end latency. |
| Pixel masks | U-Net, U-Net++, Attention U-Net, Mask R-CNN | IoU/Dice, boundary quality, per-class recall, inference cost. |
| Object identities in video | SORT, DeepSORT, ByteTrack + detector | HOTA, IDF1, MOTA, ID switches, track fragmentation. |
| Human joints / landmarks | ERT, OpenPose, HRNet, keypoint heads | PCK/AP, pixel error, occlusion robustness. |
| Local image matching | R2D2 and local descriptors | Repeatability, matching precision, localization success. |
| Video actions | TimeSformer and video Transformers | Clip-level accuracy, temporal robustness, throughput. |
| Text in images | CRNN, TrOCR and OCR pipelines | Character/word error rate, detection recall, reading order. |
| Image-text search / questions | CLIP, BLIP, BLIP-2, Florence-2, ImageBind | Retrieval recall, grounding accuracy, hallucination rate. |
| Image generation | VAE, GAN, DDPM, LDM, Imagen, DiT, SiT | FID or task-specific metrics, prompt alignment, diversity, safety. |
| 3D capture / novel views | COLMAP, NeRF, 3D Gaussian Splatting | Pose accuracy, reconstruction completeness, render quality, speed. |

### A practical evaluation checklist

- Define the output precisely. “Detect objects” is not the same as “track objects,” and “understand a video” is not a measurable specification.

- Choose a dataset that represents the deployment environment. Camera angle, resolution, lighting, class balance, occlusion and motion blur can change model rankings.

- Separate model quality from pipeline quality. A tracker depends on the detector; OCR depends on text localization; 3D reconstruction depends on camera poses and image overlap.

- Measure on target hardware. Report batch size, image size, precision mode, preprocessing, post-processing and warm-up protocol with latency.

- Inspect failure cases. Aggregate metrics can conceal systematic failures on rare classes, small objects, minorities in the dataset, unusual viewpoints or night scenes.

- Plan for maintenance. Track model versions, data drift, confidence thresholds, annotation changes, privacy requirements and retraining costs.

## 15. Name-resolution notes for the supplied list

Some entries appear to come from speech transcription. The following interpretations are used in this guide; uncertain items are marked instead of being silently corrected.

| Supplied wording | Interpretation used | Confidence / treatment |
| --- | --- | --- |
| CNN | Convolutional Neural Network | Certain; broad model family, not one named architecture. |
| Efficient GoogLeNet | GoogLeNet / Inception-v1 and EfficientNet | Split into two different architectures; “Efficient GoogLeNet” is not a standard canonical name. |
| BiTrack | ByteTrack | Likely; included as ByteTrack (2021). |
| Fast R-CNN | Fast R-CNN | Certain; distinct from Faster R-CNN. |
| CRN | CRNN | Likely in OCR context; described as CNN + recurrent sequence recognition. |
| ERT | Ensemble of Regression Trees | Likely in facial landmark/keypoint context; other meanings are possible. |
| R2D | R2D2 | Likely; described as local keypoint detector and descriptor, not pose estimation. |
| Time Transformer | TimeSformer | Likely; the canonical video Transformer name is TimeSformer. |
| VMT | Unresolved | No unique standard model identified from this abbreviation. |
| RNSRT | Unresolved | No unique standard computer-vision model identified from this spelling. |
| VLLM | VLM (vision-language model) | Likely; vLLM is also an inference-serving engine and not a vision architecture. |
| Qualify | Possibly Q-Former | Uncertain; Q-Former is a BLIP-2 component, not a standalone VLM. |
| Narrow VLM | Specialized / domain-specific VLM | Category rather than one canonical model. |
| FLIPMOV | Possibly FLIP and/or Florence-2 | Unresolved as written; both are covered separately. |
| Triplet | Triplet loss / metric learning | Certain as a training objective, not a model. |
| Airport | Unresolved | ALIGN or ImageBind may be related topics, but no correction is assumed. |
| FastClip | FastCLIP | Likely; 2024 CLIP-training optimization framework. |
| Imran | Imagen | Likely; 2022 text-to-image diffusion model. |
| EG Autoencoder | Autoencoder (AE) | Likely; treated as the general encoder-decoder family. |
| VEA | VAE | Likely; Variational Autoencoder. |
| DTN | Possibly DiT | Uncertain; DiT is Diffusion Transformer and is treated separately. |
| SIT | SiT | Likely; Scalable Interpolant Transformers (2024). |
| Colump | COLMAP | Likely; Structure-from-Motion and Multi-View Stereo pipeline. |
| NERF | NeRF | Certain; Neural Radiance Fields. |
| Gaussian splat | 3D Gaussian Splatting | Certain; 2023 real-time radiance-field rendering method. |

## 16. Conclusion: what changed across the decades

The history of computer vision is a history of changing representations and changing supervision. Early CNNs learned spatial features from labeled images. Deeper networks improved recognition, while residual and dense connections made information flow and optimization more effective. Efficient architectures made vision practical on phones and embedded devices. Detection and segmentation systems learned to localize objects and their boundaries.

No single model family wins every task. CNNs remain efficient and useful; Transformers offer flexible global interactions; geometric methods provide structure and calibration; tracking still benefits from classical assignment algorithms; and specialized systems can beat larger general models when the domain is narrow and the evaluation is sound. The practical skill is not memorizing model names.

## References and primary research

The references below prioritize original papers, conference proceedings and official research pages. Years in the main text follow the initial preprint or presentation milestone where appropriate; conference and journal publication dates may differ.

[1] LeCun et al. (1998). Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE. https://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf

[2] Krizhevsky, Sutskever & Hinton (2012). ImageNet Classification with Deep Convolutional Neural Networks. NeurIPS. https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html

[3] Simonyan & Zisserman (2014). Very Deep Convolutional Networks for Large-Scale Image Recognition. https://arxiv.org/abs/1409.1556

[4] Szegedy et al. (2014). Going Deeper with Convolutions. https://arxiv.org/abs/1409.4842

[5] He et al. (2015). Deep Residual Learning for Image Recognition. https://arxiv.org/abs/1512.03385

[6] Iandola et al. (2016). SqueezeNet: AlexNet-level accuracy with 50x fewer parameters. https://arxiv.org/abs/1602.07360

[7] Huang et al. (2016). Densely Connected Convolutional Networks. https://arxiv.org/abs/1608.06993

[8] Howard et al. (2017). MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. https://arxiv.org/abs/1704.04861

[9] Tan & Le (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. https://arxiv.org/abs/1905.11946

[10] Zivkovic & van der Heijden (2006). Efficient adaptive density estimation per image pixel for background subtraction. Pattern Recognition Letters. https://www.sciencedirect.com/science/article/pii/S0167865505003521

[11] Girshick et al. (2014). Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation (R-CNN). https://arxiv.org/abs/1311.2524

[12] Girshick (2015). Fast R-CNN. ICCV. https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Girshick_Fast_R-CNN_ICCV_2015_paper.html

[13] Ren et al. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS. https://arxiv.org/abs/1506.01497

[14] Redmon et al. (2016). You Only Look Once: Unified, Real-Time Object Detection. CVPR. https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Redmon_You_Only_Look_CVPR_2016_paper.html

[15] Lin et al. (2017). Focal Loss for Dense Object Detection. ICCV. https://arxiv.org/abs/1708.02002

[16] Carion et al. (2020). End-to-End Object Detection with Transformers (DETR). ECCV. https://ai.meta.com/research/publications/end-to-end-object-detection-with-transformers

[17] Ronneberger et al. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. https://arxiv.org/abs/1505.04597

[18] He et al. (2017). Mask R-CNN. ICCV. https://openaccess.thecvf.com/content_ICCV_2017/papers/He_Mask_R-CNN_ICCV_2017_paper.pdf

[19] Oktay et al. (2018). Attention U-Net: Learning Where to Look for the Pancreas. https://arxiv.org/abs/1804.03999

[20] Zhou et al. (2018). UNet++: A Nested U-Net Architecture for Medical Image Segmentation. https://arxiv.org/abs/1807.10165

[21] Cao et al. (2017). Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields (OpenPose). https://arxiv.org/abs/1611.08050

[22] Revaud et al. (2019). R2D2: Repeatable and Reliable Detector and Descriptor. https://arxiv.org/abs/1906.06195

[23] Bewley et al. (2016). Simple Online and Realtime Tracking (SORT). https://arxiv.org/abs/1602.00763

[24] Wojke et al. (2017). Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT). https://arxiv.org/abs/1703.07402

[25] Zhang et al. (2021). ByteTrack: Multi-Object Tracking by Associating Every Detection Box. https://arxiv.org/abs/2110.06864

[26] Dosovitskiy et al. (2020/2021). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. https://arxiv.org/abs/2010.11929

[27] Bertasius et al. (2021). Is Space-Time Attention All You Need for Video Understanding? (TimeSformer). https://arxiv.org/abs/2102.05095

[28] Li et al. (2021). TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models. https://arxiv.org/abs/2109.10282

[29] Radford et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). https://arxiv.org/abs/2103.00020

[30] Jia et al. (2021). Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision (ALIGN). https://research.google/blog/align-scaling-up-visual-and-vision-language-representation-learning-with-noisy-text-supervision/

[31] Li et al. (2022). Scaling Language-Image Pre-training via Masking (FLIP). https://arxiv.org/abs/2212.00794

[32] Li et al. (2022). BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation. https://proceedings.mlr.press/v162/li22n.html

[33] Li et al. (2023). BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. https://proceedings.mlr.press/v202/li23q.html

[34] Girdhar et al. (2023). ImageBind: One Embedding Space To Bind Them All. CVPR. https://arxiv.org/abs/2305.05665

[35] Xiao et al. (2024). Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks. CVPR. https://arxiv.org/abs/2311.06242

[36] Wei et al. (2024). FastCLIP: A Suite of Optimization Techniques to Accelerate CLIP Training with Limited Resources. https://arxiv.org/abs/2407.01445

[37] Kingma & Welling (2013). Auto-Encoding Variational Bayes. https://arxiv.org/abs/1312.6114

[38] Goodfellow et al. (2014). Generative Adversarial Nets. NeurIPS. https://proceedings.neurips.cc/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html

[39] Ho et al. (2020). Denoising Diffusion Probabilistic Models. NeurIPS. https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html

[40] Rombach et al. (2021/2022). High-Resolution Image Synthesis with Latent Diffusion Models. https://arxiv.org/abs/2112.10752

[41] Saharia et al. (2022). Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding (Imagen). NeurIPS. https://proceedings.neurips.cc/paper_files/paper/2022/hash/ec795aeadae0b7d230fa35cbaf04c041-Abstract-Conference.html

[42] Peebles & Xie (2022). Scalable Diffusion Models with Transformers (DiT). https://arxiv.org/abs/2212.09748

[43] Ma et al. (2024). SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers. ECCV. https://arxiv.org/abs/2401.08740

[44] Schönberger & Frahm (2016). Structure-from-Motion Revisited (COLMAP). CVPR. https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf

[45] Mildenhall et al. (2020). NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. https://arxiv.org/abs/2003.08934

[46] Kerbl et al. (2023). 3D Gaussian Splatting for Real-Time Radiance Field Rendering. https://arxiv.org/abs/2308.04079

[47] Kazemi & Sullivan (2014). One Millisecond Face Alignment with an Ensemble of Regression Trees. CVPR. https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Kazemi_One_Millisecond_Face_2014_CVPR_paper.html

[48] Shi, Bai & Yao (2015). An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition (CRNN). https://arxiv.org/abs/1507.05717

[49] Sun et al. (2019). Deep High-Resolution Representation Learning for Human Pose Estimation (HRNet). https://arxiv.org/abs/1902.09212

## Selected references for the 2021–2026 video-research expansion

The following primary papers and official research pages support the added video section. Some pages describe a project or model release rather than a peer-reviewed paper; the document labels those cases.

[50] Arnab et al. (2021). *ViViT: A Video Vision Transformer.* ICCV. https://arxiv.org/abs/2103.15691

[51] Bertasius et al. (2021). *Is Space-Time Attention All You Need for Video Understanding?* (TimeSformer). ICML. https://proceedings.mlr.press/v139/bertasius21a.html

[52] Liu et al. (2021). *Video Swin Transformer.* https://arxiv.org/abs/2106.13230

[53] Ho et al. (2022). *Video Diffusion Models.* https://arxiv.org/abs/2204.03458

[54] Tong et al. (2022). *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training.* NeurIPS. https://arxiv.org/abs/2203.12602

[55] Ho et al. (2022). *Imagen Video: High Definition Video Generation with Diffusion Models.* https://arxiv.org/abs/2210.02303

[56] Meta AI (2022). *Introducing Make-A-Video.* https://ai.meta.com/blog/generative-ai-text-to-video/

[57] Li et al. (2022). *MViTv2: Improved Multiscale Vision Transformers for Classification and Detection.* CVPR. https://openaccess.thecvf.com/content/CVPR2022/html/Li_MViTv2_Improved_Multiscale_Vision_Transformers_for_Classification_and_Detection_CVPR_2022_paper.html

[58] Cheng & Schwing (2022). *XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model.* ECCV. https://arxiv.org/abs/2207.07115

[59] Zhang et al. (2022). *ActionFormer: Localizing Moments of Actions with Transformers.* https://arxiv.org/abs/2202.07925

[60] Blattmann et al. (2023). *Align Your Latents: High-Resolution Video Synthesis with Latent Diffusion Models.* CVPR. https://arxiv.org/abs/2304.08818

[61] Blattmann et al. (2023). *Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets.* https://arxiv.org/abs/2311.15127

[62] Guo et al. (2023/2024). *AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning.* ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/94894cf9bab20c00f6eaaff3b7f2be70-Abstract-Conference.html

[63] Wang et al. (2023). *VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking.* https://arxiv.org/abs/2303.16727

[64] Karaev et al. (2023). *CoTracker: It is Better to Track Together.* https://arxiv.org/abs/2307.07635

[65] Doersch et al. (2023). *TAPIR: Tracking Any Point with per-frame Initialization and temporal Refinement.* ICCV. https://deepmind.google/research/publications/26336/

[66] Cheng et al. (2023). *Tracking Anything with Decoupled Video Segmentation* (DEVA). ICCV. https://arxiv.org/abs/2309.03903

[67] Bar-Tal et al. (2024). *Lumiere: A Space-Time Diffusion Model for Video Generation.* https://arxiv.org/abs/2401.12945

[68] OpenAI (2024). *Video Generation Models as World Simulators* (Sora technical report). https://openai.com/index/video-generation-models-as-world-simulators/

[69] Kondratyuk et al. (2024). *VideoPoet: A Large Language Model for Zero-Shot Video Generation.* ICML. https://proceedings.mlr.press/v235/kondratyuk24a.html

[70] Wang et al. (2024). *InternVideo2: Scaling Foundation Models for Multimodal Video Understanding.* https://arxiv.org/abs/2403.15377

[71] Zhao et al. (2024). *VideoPrism: A Foundational Visual Encoder for Video Understanding.* ICML. https://proceedings.mlr.press/v235/zhao24f.html

[72] Cheng et al. (2024). *Putting the Object Back into Video Object Segmentation* (Cutie). CVPR. https://openaccess.thecvf.com/content/CVPR2024/html/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.html

[73] Meta AI (2024). *SAM 2: Segment Anything in Images and Videos.* https://ai.meta.com/research/publications/sam-2-segment-anything-in-images-and-videos/

[74] Li et al. (2024). *VideoMamba: State Space Model for Efficient Video Understanding.* https://arxiv.org/abs/2403.06977

[75] Yang et al. (2024/2025). *CogVideoX: Text-to-Video Diffusion Models with an Expert Transformer.* ICLR 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/ce31378e9f41d8907e97dab172b6c559-Abstract-Conference.html

[76] Zheng et al. (2024). *Open-Sora: Democratizing Efficient Video Production for All.* https://arxiv.org/abs/2412.20404

[77] Lin et al. (2024). *Open-Sora Plan: Open-Source Large Video Generation Model.* https://arxiv.org/abs/2412.00131

[78] Kong et al. (2024). *HunyuanVideo: A Systematic Framework For Large Video Generative Models.* https://arxiv.org/abs/2412.03603

[79] HaCohen et al. (2025 preprint). *LTX-Video: Realtime Video Latent Diffusion.* https://arxiv.org/abs/2501.00103

[80] Yang et al. (2025). *Wan: Open and Advanced Large-Scale Video Generative Models.* https://arxiv.org/abs/2503.20314

[81] Sand.ai et al. (2025). *MAGI-1: Autoregressive Video Generation at Scale.* https://arxiv.org/abs/2505.13211

[82] NVIDIA (2025). *Cosmos World Foundation Models Openly Available to Physical AI Developers.* https://blogs.nvidia.com/blog/cosmos-world-foundation-models/

[83] NVIDIA (2025). *Cosmos Predict-2: A Foundation for Your Own World Model.* https://developer.nvidia.com/blog/develop-custom-physical-ai-foundation-models-with-nvidia-cosmos-predict-2/

[84] Chen et al. (2025). *LongVILA: Scaling Long-Context Visual Language Models for Long Videos.* https://research.nvidia.com/labs/eai/publication/longvila/

[85] Qwen Team (2025). *Qwen2.5-VL.* https://qwenlm.github.io/blog/qwen2.5-vl/

[86] Chen et al. (2025). *Eagle 2.5: Boosting Long-Context Post-Training for Frontier Vision-Language Models.* NeurIPS. https://proceedings.neurips.cc/paper_files/paper/2025/hash/833295cb9278a3ba973842a94ea68e3c-Abstract-Conference.html

[87] Xu et al. (2025/2026). *StreamingVLM: Real-Time Understanding for Infinite Video Streams.* ICLR 2026. https://openreview.net/pdf/9fc4fe0ddb6a5275318a7e2fdfff43f16fddb7a1.pdf

[88] Meta AI (2025). *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.* https://ai.meta.com/research/publications/v-jepa-2-self-supervised-video-models-enable-understanding-prediction-and-planning/

[89] Meta AI (2025). *SAM 3: Segment Anything with Concepts.* https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/

[90] Zhang et al. (2025). *Multiple Object Tracking as ID Prediction* (MOTIP). CVPR. https://ieeexplore.ieee.org/document/11094196/

[91] NVIDIA (2026). *Accelerating Diffusion Models with an Open, Plug-and-Play Offering* (FastGen). https://developer.nvidia.com/blog/accelerating-diffusion-models-with-an-open-plug-and-play-offering

[92] Wu et al. (2026). *Motion Attribution for Video Generation* (Motive). https://research.nvidia.com/publication/2026-01_motion-attribution-video-generation

[93] NVIDIA (2026). *Cosmos 3: Omnimodal World Models for Physical AI.* https://arxiv.org/abs/2606.02800

[94] Zhao et al. (2026). *SANA-Streaming: Real-time Streaming Video Editing with Hybrid Diffusion Transformer.* https://arxiv.org/abs/2605.30409

[95] Chen et al. (2026). *SANA-Video 2.0: Hybrid Linear Attention with Attention Residuals for Efficient Video Generation.* https://arxiv.org/abs/2607.21553

[96] Li et al. (2026). *Sol Video Inference Engine: Agent-Native Full-Stack Acceleration Framework for Efficient Video Generation.* https://research.nvidia.com/labs/eai/publication/sol-engine/

[97] Shaul et al. (2026). *FastGen-PDD: Parallel Decoding Distillation for Image and Video Generation.* https://research.nvidia.com/publication/2026-07_fastgen-pdd-parallel-decoding-distillation-image-and-video-generation

[98] Yang et al. (2026). *HorizonRelight: Relighting Long-horizon Videos Consistently via Diffusion Transformers.* https://research.nvidia.com/publication/2026-08_horizonrelight-relighting-long-horizon-videos-consistently-diffusion

[99] Liang et al. (2025). *DiffusionRenderer: Neural Inverse and Forward Rendering with Video Diffusion Models.* CVPR. https://arxiv.org/abs/2501.18590

[100] Yang et al. (2024). *Real-time Photorealistic Dynamic Scene Representation and Rendering with 4D Gaussian Splatting.* ICLR. https://proceedings.iclr.cc/paper_files/paper/2024/hash/26230ff5299de0929d03ed3576c3bbf9-Abstract-Conference.html

[101] King et al. (2026). *Gen4U: Unifying Video Generation and Understanding via Diffusion.* https://arxiv.org/abs/2607.06856

[102] Huang et al. (2022). *FlowFormer: A Transformer Architecture for Optical Flow.* ECCV. https://arxiv.org/abs/2203.16194

