# 🫁 Lung Disease Detection from Chest X-Rays
### A Comparative Deep Learning Study — CS363 Machine Learning, October University MSA

> **Instructors:** Assoc Prof. Nermin Abd El-Wahab · Dr. Ebtsam El-Hussany  
> **TAs:** Eng. Omnia Fawzy · Eng. Youssef Araby · Eng. Mazen Ashraf · Eng. Ahmed Yasser

---
## Web : https://huggingface.co/spaces/eyad222/Pnu_App
## 👥 Team

| Name | ID | Model |
|---|---|---|
| Eyad Magdy *(Team Lead)* | 245479 | EfficientNet-B3 + CBAM ⭐ |
| Adel Sobhy | 240095 | VGG16 |
| Hana Ayman | 240245 | ResNet18 |
| Mohamed Salah | 247151 | DenseNet121 |
| Serag Eldin | 245083 | LNet |

---

## 📋 Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset](#2-dataset)
3. [Data Preprocessing](#3-data-preprocessing)
4. [Models](#4-models)
   - [LNet](#41-lnet--serag-eldin)
   - [DenseNet121](#42-densenet121--mohamed-salah)
   - [ResNet18](#43-resnet18--hana-ayman)
   - [VGG16](#44-vgg16--adel-sobhy)
   - [EfficientNet-B3 + CBAM ⭐](#45-efficientnet-b3--cbam--eyad-magdy--novel-approach)
5. [Training Setup](#5-training-setup)
6. [Results & Comparative Analysis](#6-results--comparative-analysis)
7. [Confusion Matrices](#7-confusion-matrices)
8. [Loss Curves](#8-loss-curves)
9. [Explainable AI — CBAM Saliency Maps](#9-explainable-ai--cbam-saliency-maps)
10. [Error Analysis](#10-error-analysis)
11. [Literature Review](#11-literature-review)
12. [References](#12-references)

---

## 1. Problem Statement

Pulmonary diseases such as COVID-19, Viral Pneumonia, and Lung Opacity account for millions of deaths annually. The COVID-19 pandemic exposed the systemic limitations of manual radiological diagnosis — radiologists are scarce in low- and middle-income countries, diagnostic turnaround times are long, and inter-reader variability introduces clinical risk.

Chest X-ray (CXR) imaging remains the most accessible front-line diagnostic tool worldwide, making automated CXR analysis a high-impact target for machine learning.

**This project develops, benchmarks, and critically evaluates five deep learning models for multiclass lung disease classification from CXR images**, distinguishing among:

| Class | Description |
|---|---|
| `Normal` | Healthy lung with clear parenchyma |
| `Lung Opacity` | Non-COVID lung infection with patchy consolidation |
| `COVID-19` | Bilateral ground-glass opacities in peripheral zones |
| `Viral Pneumonia` | Interstitial infiltrates across lung fields |

Beyond replicating prior work, we propose a **novel architecture combining EfficientNet-B3 with a Convolutional Block Attention Module (CBAM)** and built-in XAI to address the dual challenge of high accuracy and clinical interpretability.

---

## 2. Dataset

**COVID-19 Radiography Database** — created by researchers at Qatar University and the University of Dhaka, in collaboration with medical doctors from Pakistan and Malaysia.

🔗 [Kaggle Dataset Link](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

### Class Distribution

| Class | Original | After Augmentation | Source |
|---|---|---|---|
| Normal | 10,192 | 10,192 | RSNA (8,851) + Kaggle (1,341) |
| Lung Opacity | 6,012 | 8,000 | RSNA CXR Dataset |
| COVID-19 | 3,616 | 8,000 | padchest, GitHub, SIRM, Kaggle |
| Viral Pneumonia | 1,345 | 8,000 | Chest X-Ray Images (Kaggle) |
| **Total** | **21,165** | **34,192** | |

All images are **299×299 PNG** files. For training they are resized to **224×224**.

### Key Challenges

- **Class imbalance** — Normal outnumbers Viral Pneumonia by **7.6:1**
- **Heterogeneous sources** — COVID-19 images come from 7+ repositories with differing scanners and acquisition protocols (domain shift)
- **Visual similarity** — COVID-19 and Viral Pneumonia share overlapping bilateral ground-glass opacity patterns
- **No patient metadata** — demographics absent; no clinical stratification possible

---

## 3. Data Preprocessing

A **single unified pipeline** was applied across all five models to ensure performance differences are attributable solely to architecture — not data handling. This directly addresses the fair-comparison gap identified in Siddiqi & Javaid (2024).

### Augmentation Pipeline (applied to minority classes only)

```python
augment = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),          # ±10° — realistic positioning variation
    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05),             # ±5% shift
        scale=(0.95, 1.05)                  # ±5% scale
    ),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
    transforms.ToTensor()
])
```

> `RandomHorizontalFlip` is anatomically valid for CXR — left/right lung appearance is symmetric for classification.  
> Rotations and affine transforms reflect realistic patient positioning without introducing implausible artefacts.

### Label Encoding

```python
label_map = {
    "Normal": 0,
    "Lung_Opacity": 1,
    "COVID": 2,
    "Viral Pneumonia": 3
}
```

### Dataset Split

| Split | Ratio | Strategy |
|---|---|---|
| Train | 70% | Stratified by class |
| Validation | 15% | Stratified by class |
| Test | 15% | Stratified by class, **never seen during training** |

All normalization statistics and augmentation parameters were derived exclusively from the training set and applied uniformly to validation and test sets to **prevent data leakage**.

### Pipeline Order

```
Load image (OpenCV, BGR→Gray)
        ↓
Augment minority classes → target 8,000 per class
        ↓
Resize to 224×224
        ↓
Random flip + affine (train only)
        ↓
Normalize (mean=0.485, std=0.229)
        ↓
Convert to tensor
        ↓
Encode labels as integers {0,1,2,3}
        ↓
Stratified split 70 / 15 / 15
        ↓
DataLoader (batch=32, shuffle=True for train only)
```

---

## 4. Models

### 4.1 LNet — *Serag Eldin*

A **lightweight custom CNN trained from scratch**, inspired by LightPneumoNet (Chauhan et al., 2025). Designed as a parameter-efficient baseline requiring no pre-trained weights.

**Architecture:**
- 4 convolutional blocks: 16 → 32 → 64 → 128 filters
- 5×5 kernels in early blocks, 3×3 in deeper blocks
- MaxPooling + ReLU after each block
- 2 fully-connected Dense layers
- Dropout(0.2) regularisation
- ~**400K trainable parameters** — 200× more efficient than DenseNet201

**Hyperparameters:**

| Parameter | Value |
|---|---|
| Pretrained weights | None (trained from scratch) |
| Optimiser | Adam |
| Learning rate | 1e-3 |
| Batch size | 32 |
| Epochs | 10 |
| Dropout | 0.2 |
| Loss | CrossEntropyLoss |

---

### 4.2 DenseNet121 — *Mohamed Salah*

Each layer receives feature maps from **all preceding layers**:

$$x_l = H_l([x_0, x_1, \ldots, x_{l-1}])$$

Dense connectivity maximises feature reuse, combats vanishing gradients, and requires fewer parameters than architectures of comparable depth. 121 layers, ~7.9M parameters.

**Hyperparameters:**

| Parameter | Value |
|---|---|
| Pretrained weights | ImageNet |
| Optimiser | Adam |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Epochs | 10 |
| Fine-tuning | All layers unfrozen |
| Loss | CrossEntropyLoss |

---

### 4.3 ResNet18 — *Hana Ayman*

Residual (skip) connections allow gradients to flow directly through the network:

$$y = \mathcal{F}(x, \{W_i\}) + x$$

This resolves the vanishing gradient problem in deep networks. 18 layers in four residual stages (64→128→256→512 filters). ~11.7M parameters. **Fastest inference** of all transfer learning models at 2.85ms/sample.

**Hyperparameters:**

| Parameter | Value |
|---|---|
| Pretrained weights | ImageNet |
| Optimiser | Adam |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Epochs | 10 |
| Classification head | Linear(512 → 4) |
| Loss | CrossEntropyLoss |

---

### 4.4 VGG16 — *Adel Sobhy*

A uniform architecture of **13 convolutional layers** (all 3×3 kernels) and 3 fully-connected layers — 138M parameters total. Stacking small convolutions approximates larger receptive fields. Serves as the canonical large-model baseline.

**Hyperparameters:**

| Parameter | Value |
|---|---|
| Pretrained weights | ImageNet |
| Optimiser | SGD (momentum=0.9) |
| Learning rate | 1e-3 |
| Batch size | 32 |
| Epochs | 10 |
| Dropout | 0.5 (FC layers) |
| Loss | CrossEntropyLoss |

---

### 4.5 EfficientNet-B3 + CBAM — *Eyad Magdy* ⭐ Novel Approach

Our primary novel contribution. The **full forward pass**:

$$\hat{y} = \text{Softmax}\!\bigl(W \cdot \text{GAP}(\text{CBAM}(\mathbf{F}(x)))\bigr)$$

where $\mathbf{F}$ is the EfficientNet-B3 feature extractor, CBAM applies sequential channel and spatial attention gates, and GAP collapses the 1280-channel feature map before the classification head.

#### Stage 1 — EfficientNet-B3 Backbone

Compound scaling of width ($\beta$), depth ($\alpha$), and resolution ($\gamma$):

$$\text{depth} = \alpha^\phi,\quad \text{width} = \beta^\phi,\quad \text{resolution} = \gamma^\phi \quad \text{s.t.}\; \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$$

Pre-trained on ImageNet. Outputs a **1280 × H' × W'** feature map.

#### Stage 2 — Channel Attention

*Answers: which feature channels carry discriminative pathological information?*

$$M_c = \sigma\!\bigl(\text{MLP}(\mathbf{f}^{\text{avg}}) + \text{MLP}(\mathbf{f}^{\text{max}})\bigr) \in \mathbb{R}^{C}$$
$$F' = M_c \otimes F$$

- GAP + GMP on input → two channel descriptors
- Both passed through a **shared** MLP (bottleneck reduction r=16)
- Shared weights halve parameters and force a compact unified representation
- Sigmoid-gated scale applied channel-wise

```python
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(                          # shared MLP
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx  = self.fc(self.max_pool(x).view(b, c))
        scale = self.sigmoid(avg + mx).view(b, c, 1, 1)
        return x * scale
```

#### Stage 3 — Spatial Attention (Built-in XAI)

*Answers: where in the image should the model focus?*

$$M_s = \sigma\!\left(\text{Conv}_{7\times7}\!\left([A^{\text{avg}};\, A^{\text{max}}]\right)\right) \in \mathbb{R}^{1 \times H \times W}$$
$$F'' = M_s \otimes F'$$

- Average and max pooled across the channel dimension → two 1×H×W maps
- Concatenated and passed through a **7×7 convolution** (large kernel to capture long-range bilateral COVID-19 patterns)
- The sigmoid output **IS the built-in XAI heatmap** — no Grad-CAM needed

```python
class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        scale = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * scale          # ← scale is the XAI saliency map
```

#### Stage 4 — Classification Head

```python
self.pool       = nn.AdaptiveAvgPool2d(1)    # (B,1280,H',W') → (B,1280,1,1)
self.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(1280, num_classes)              # 4-class logits
)
```

#### Full Model

```python
class EfficientNetCBAM(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        base            = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
        self.features   = base.features          # backbone → 1280-ch feature map
        self.cbam       = CBAM(in_channels=1280) # channel + spatial attention
        self.pool       = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280, num_classes)
        )

    def forward(self, x):
        x = self.features(x)      # EfficientNet-B3 feature extraction
        x = self.cbam(x)          # channel → spatial attention
        x = self.pool(x)          # global average pool
        x = x.flatten(1)
        x = self.classifier(x)    # 4-class logits
        return x
```

**Hyperparameters:**

| Parameter | Value |
|---|---|
| Pretrained weights | ImageNet (EfficientNet-B3) |
| CBAM reduction ratio | r = 16 |
| Spatial attention kernel | 7×7 |
| CBAM position | After `base.features`, before GAP |
| Optimiser | Adam |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Epochs | 10 |
| Dropout | 0.3 |
| Loss | CrossEntropyLoss |

---

## 5. Training Setup

All models share an identical training loop for fair comparison:

```python
def train_model(model, train_loader, val_loader, device, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        # ── TRAIN ──
        model.train()
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(imgs.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()

        # ── VALIDATE ──
        model.eval()
        with torch.no_grad():
            for imgs, labels in val_loader:
                preds = torch.argmax(model(imgs.to(device)), dim=1)
                # accumulate y_true, y_pred → accuracy, weighted F1
```

> **Adam** with lr=1e-4 adapts per-parameter learning rates, accelerating convergence of fine-tuned backbones.  
> **CrossEntropyLoss** combines LogSoftmax + NLLLoss internally, providing numerical stability for 4-class logits.  
> **`torch.no_grad()`** during validation disables gradient computation, halving memory usage.

---

## 6. Results & Comparative Analysis

### Performance Table

| Model | Accuracy | Precision | Recall | F1-Score | Inference (ms/sample) |
|---|---|---|---|---|---|
| LNet | 91.26% | 91.49% | 91.26% | 91.19% | 3.47 |
| ResNet18 | 96.40% | 96.42% | 96.40% | 96.40% | 2.85 |
| VGG16 | 97.16% | 97.20% | 97.16% | 97.16% | 7.45 |
| DenseNet121 | 97.31% | 97.32% | 97.31% | 97.30% | 4.53 |
| **EfficientNet-B3 + CBAM** ⭐ | **97.34%** | **97.35%** | **97.34%** | **97.34%** | 6.95 |

### Key Observations

- **EfficientNet-B3+CBAM** achieves the highest accuracy (97.34%) and F1 across all metrics, while being the only model with built-in XAI
- **Transfer learning dominates**: all 4 pretrained models substantially outperform LNet (trained from scratch), confirming ImageNet features transfer well even to grayscale medical images
- **Best speed-accuracy trade-off**: ResNet18 at 2.85ms/96.40% — best choice for latency-sensitive real-time screening
- **Heaviest model**: VGG16 (138M params, 7.45ms) second-slowest but third-best accuracy — poor efficiency ratio
- **Dominant failure mode** across all models: **Normal ↔ Lung Opacity confusion** — early-stage Lung Opacity produces diffuse haziness indistinguishable from normal CXR, consistent with radiological literature
- **LNet gap**: 91.26% vs 97.34% (6 percentage points) quantifies the value of ImageNet pre-training on this task

### Architecture Efficiency Comparison

| Model | Params | Accuracy | Acc/Param Efficiency |
|---|---|---|---|
| LNet | ~400K | 91.26% | Highest raw efficiency |
| ResNet18 | ~11.7M | 96.40% | Best speed-accuracy |
| DenseNet121 | ~7.9M | 97.31% | Best accuracy-per-param (pretrained) |
| **EfficientNet-B3+CBAM** | ~12M | **97.34%** | **Best accuracy + XAI** |
| VGG16 | ~138M | 97.16% | Worst efficiency |

---

## 7. Confusion Matrices

> Classes: **0** = Normal · **1** = Lung Opacity · **2** = COVID-19 · **3** = Viral Pneumonia

### LNet

![LNet Confusion Matrix](web/lnet_confusion_matrix.png)

| | Normal | Lung Opacity | COVID-19 | Viral Pneumonia |
|---|---|---|---|---|
| **Normal** | 962 | 46 | 10 | 2 |
| **Lung Opacity** | 139 | 625 | 35 | 1 |
| **COVID-19** | 26 | 23 | 749 | 2 |
| **Viral Pneumonia** | 13 | 1 | 1 | 785 |

> Largest error: **139 Normal → Lung Opacity** (14.4% of Normal samples) — model lacks pretrained features to distinguish subtle textural differences.

---

### DenseNet121

![DenseNet121 Confusion Matrix](web/densenet_confusion_matrix.png)

| | Normal | Lung Opacity | COVID-19 | Viral Pneumonia |
|---|---|---|---|---|
| **Normal** | 987 | 23 | 3 | 7 |
| **Lung Opacity** | 53 | 745 | 2 | 0 |
| **COVID-19** | 2 | 2 | 796 | 0 |
| **Viral Pneumonia** | 0 | 0 | 0 | 800 |

> **Perfect Viral Pneumonia classification (0 errors)**. COVID-19 near-perfect (2 errors). Dense feature reuse captures bilateral ground-glass opacity patterns distinctively.

---

### ResNet18

![ResNet18 Confusion Matrix](web/resnet_confusion_matrix.png)

| | Normal | Lung Opacity | COVID-19 | Viral Pneumonia |
|---|---|---|---|---|
| **Normal** | 984 | 29 | 3 | 4 |
| **Lung Opacity** | 55 | 738 | 7 | 0 |
| **COVID-19** | 7 | 15 | 777 | 1 |
| **Viral Pneumonia** | 2 | 0 | 0 | 798 |

> Epoch-1 validation spike (val_loss=1.02 vs train_loss=0.23) indicates early instability, resolved by epoch 6. Seven COVID-19 → Lung Opacity errors reflect genuine visual similarity.

---

### VGG16

![VGG16 Confusion Matrix](web/vgg_confusion_matrix.png)

---

### EfficientNet-B3 + CBAM ⭐

![EfficientNet-B3+CBAM Confusion Matrix](web/efficientnet_confusion_matrix.png)

| | Normal | Lung Opacity | COVID-19 | Viral Pneumonia |
|---|---|---|---|---|
| **Normal** | 965 | 48 | 3 | 4 |
| **Lung Opacity** | 31 | 769 | 0 | 0 |
| **COVID-19** | 2 | 3 | 795 | 0 |
| **Viral Pneumonia** | 0 | 0 | 0 | 800 |

> Lowest Normal→Lung Opacity errors (31, vs 139 for LNet). CBAM spatial attention likely focuses on localised consolidation zones rather than global diffuse haziness. **Zero Viral Pneumonia errors**.

---

## 8. Loss Curves

> Training loss (blue) vs Validation loss (orange). Convergence without divergence = no overfitting.

### LNet

![LNet Loss Curve](web/lnet_loss_curve.png)

Slowest convergence — expected for training from scratch. Train loss: 0.676 → 0.233. Val loss tracks closely, no overfitting.

---

### DenseNet121

![DenseNet121 Loss Curve](web/densenet_loss_curve.png)

Fast convergence. Train loss: 0.225 → 0.047. Val loss stable, no divergence. Final val F1: **0.9718**.

---

### ResNet18

![ResNet18 Loss Curve](web/resnet_loss_curve.png)

Spike in epoch 1 (val_loss=1.02). Resolves by epoch 6. Stable thereafter. Final val F1: **0.9649**.

---

### VGG16

![VGG16 Loss Curve](web/vgg_loss_curve.png)

---

### EfficientNet-B3 + CBAM ⭐

![EfficientNet-B3+CBAM Loss Curve](web/efficientnet_loss_curve.png)

Smoothest convergence of all models. Train loss: 0.285 → 0.044. Val loss: 0.118 → 0.081. No overfitting. Final val F1: **0.9761** — highest across all models.

---

## 9. Explainable AI — CBAM Saliency Maps

### Why XAI Matters Here

Siddiqi & Javaid (2024) documented that a CXR classification model achieved **AUC 0.88 with the entire lung region occluded** — proving the model attended to background scanner artefacts rather than pathological tissue. High accuracy alone is insufficient evidence of clinical validity.

CBAM's Spatial Attention module produces a **native saliency map** $M_s \in \mathbb{R}^{1 \times H \times W}$ as a direct output of its forward pass — no post-hoc gradient computation required. Overlaying $M_s$ on the original CXR allows direct verification that model attention falls within lung parenchyma.

$$M_s = \sigma\!\left(\text{Conv}_{7\times7}\!\left([\text{AvgPool}_C(F');\, \text{MaxPool}_C(F')]\right)\right)$$

The **7×7 kernel** is deliberately large — bilateral COVID-19 opacity patterns span large portions of the lung field and require wide spatial context.

---

### XAI Result 1

![XAI Saliency Map 1](web/xai1.png)

Spatial attention heatmap overlaid on CXR. Warmer regions indicate spatial locations weighted most heavily in the classification decision. Attention should concentrate on lung parenchyma — particularly peripheral lower zones in COVID-19.

---

### XAI Result 2

![XAI Saliency Map 2](web/xai2.png)

Second saliency result. Comparing attention patterns across classes reveals whether the model has learned class-specific radiological features (bilateral for COVID-19 vs unilateral for Lung Opacity vs clear for Normal).

---

### XAI Result 3

![XAI Saliency Map 3](web/xai3.png)

Third saliency result. If attention focuses on scanner borders or background anatomy rather than lung tissue, it would signal artefact-driven predictions — the failure mode CBAM is designed to suppress.

---

## 10. Error Analysis

### Per-Model Dominant Errors

| Model | Primary Error | Count | % of Class |
|---|---|---|---|
| LNet | Normal → Lung Opacity | 139 | 14.4% |
| ResNet18 | Normal → Lung Opacity | 55 | 5.7% |
| DenseNet121 | Normal → Lung Opacity | 53 | 5.4% |
| VGG16 | — | — | — |
| EfficientNet-B3+CBAM | Normal → Lung Opacity | 31 | 3.1% |

The **Normal ↔ Lung Opacity** confusion is the universal, persistent failure mode across all architectures. This aligns with clinical reality — early-stage Lung Opacity produces subtle, diffuse haziness that is challenging even for experienced radiologists. CBAM's spatial attention most effectively reduces this confusion by gating on localised consolidation zones.

**Viral Pneumonia** is consistently well-classified across all architectures. After augmentation-based class balancing, its interstitial pattern becomes more visually distinct.

### Limitations

- All models trained for **10 epochs only** — longer training with LR scheduling would improve LNet convergence and reduce ResNet18's epoch-1 instability
- **No external validation** — all results on a held-out split from the same database; generalisability to other hospitals/scanners not verified
- **No patient metadata** — integrating clinical variables (age, symptoms, SpO₂) could improve diagnostic precision substantially
- **Domain mismatch** — EfficientNet-B3 is pretrained on RGB ImageNet images; CXRs are grayscale (replicated to 3 channels), a mismatch a grayscale-native backbone would avoid
- **XAI not quantitatively audited** — saliency maps are inspected qualitatively; no IoU against radiologist-annotated lung masks

### Future Improvements

- Cosine annealing or cyclical LR scheduling
- Extend training to 30–50 epochs with early stopping
- Vision Transformer (ViT) backbone as identified by Siddiqi & Javaid as highest-potential frontier
- Ensemble of DenseNet121 + EfficientNet-B3+CBAM to further reduce Normal/Lung Opacity confusion
- External validation on NIH ChestX-ray14 or MIMIC-CXR
- Quantitative CBAM saliency audit against radiologist lung segmentation masks (IoU)

---

## 11. Literature Review

### EL Asnaoui et al. (2020) — Multi-Architecture Benchmark
**Nine DCNN architectures benchmarked** (VGG16/19, InceptionV3, Xception, ResNet50, Inception ResNet V2, DenseNet201, MobileNet V2, custom CNN) on the 5,856-image Kermany binary dataset under identical conditions. ResNet50 tops at 96.61%; Xception severely overfits (95.45% train vs 69.03% val).

> **Relevance:** Empirical foundation for our architecture selection. Confirms residual and depthwise-separable families outperform VGG. CLAHE preprocessing pipeline replicated in our workflow.

### Siddiqi & Javaid (2024) — Comprehensive Survey
**140 studies synthesised (2020–2023)**. Critical finding: a model achieved AUC 0.88 with the entire lung occluded — many high-accuracy results reflect scanner artefacts, not genuine pathological recognition. ViTs identified as highest-potential frontier.

> **Relevance:** Directly motivates our CBAM XAI integration. Functions as a pre-flight checklist — every architectural and evaluation decision in our project is checked against its identified failure modes.

### Nawaz et al. (2023) — ResNet101 + Classical ML Hybrid
**Two-stage pipeline**: ResNet101 feature extractor + SVM/KNN classifier. ResNet101-SVM achieves 98.56% COVID-19 accuracy, consistently outperforming end-to-end Softmax on datasets under 7,000 images.

> **Relevance:** Decoupling feature extraction from classification is effective on small medical datasets. Dataset construction strategy (combining multi-repository sources with explicit class balancing) informs our data preparation.

### Chauhan et al. (2025) — LightPneumoNet
**388K-parameter CNN** achieving 99.49% recall, matching ResNet152V2 (83.8M params). Grayscale input outperforms RGB for CXR classification. Class weights encode clinical priority (minimise false negatives).

> **Relevance:** Direct inspiration for our LNet baseline. Demonstrates custom lightweight architectures can compete with large models on recall when clinical priorities are encoded into the loss function.

---

## 12. References

```
[1] M.E.H. Chowdhury et al., "Can AI help in screening Viral and COVID-19 pneumonia?"
    IEEE Access, Vol. 8, 2020, pp. 132665–132676.

[2] T. Rahman et al., "Exploring the Effect of Image Enhancement Techniques on
    COVID-19 Detection using Chest X-ray Images."
    arXiv:2012.02238, 2020.

[3] K. EL Asnaoui, Y. Chawki, A. Idri, "Automated methods for detection and
    classification pneumonia based on x-ray images using deep learning."
    Springer, 2021.

[4] S. Siddiqi and R. Javaid, "A comprehensive survey of deep learning techniques
    for pneumonia detection from chest X-rays."
    Artificial Intelligence in Medicine, 2024.

[5] W. Nawaz et al., "COVID-19 detection from chest x-ray images using ResNet101
    and classical machine learning." IEEE Access, 2023.

[6] P. Chauhan, P. Gupta, M. Doja, "LightPneumoNet: a lightweight CNN for
    pneumonia detection from chest X-rays."
    Expert Systems with Applications, 2025.
```

---

<div align="center">

**October University for Modern Sciences and Arts (MSA) · Faculty of Computer Science**  
CS363 Machine Learning · 2025

*Eyad Magdy · Adel Sobhy · Hana Ayman · Mohamed Salah · Serag Eldin*

</div>
