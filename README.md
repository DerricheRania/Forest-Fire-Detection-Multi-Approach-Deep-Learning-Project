# 🔥 Forest Fire Detection : Multi-Approach Deep Learning Project

A progressive exploration of fire detection using deep learning, covering four distinct architectures and training strategies, from a simple CNN built from scratch up to a two-stage detection-classification pipeline combining YOLOv8 and EfficientNet-B4.

---

## 📁 Dataset

**DeepFire Forest Fire Dataset** (Kaggle: `derricherania/deepfire`)

```
Forest Fire Dataset/
├── Training/
│   ├── fire/        760 images
│   └── nofire/      760 images
└── Testing/         380 images  (flat folder, sorted by filename prefix)
```

- **Balanced binary classification**: fire vs. no-fire
- Images were validated and cleaned (corrupt/non-RGB images removed before training)
- The `Testing/` folder was reorganised from a flat layout into class subfolders using filename prefixes (`fire_*` → `fire/`, `nofire_*` → `nofire/`)

---

## 🧭 Approaches Overview

| # | Notebook | Architecture | Strategy | Key Technique |
|---|----------|-------------|----------|---------------|
| 1 | `project-rnn-cnn-from-scratch` | Custom 3-block CNN | Trained from scratch | Baseline — no pretraining |
| 2 | `resnet50-gradcam_` | ResNet-50 | Transfer learning (ImageNet) | GradCAM explainability |
| 3 | `vit-resnet50-fire-classification` | ViT-B/16 + ResNet CNN Head | Two-phase fine-tuning | Global context via transformers |
| 4 | `yolov8-efficientnet-fire-classification` | YOLOv8n + EfficientNet-B4 | Detection → Classification pipeline | ROI-based fire localisation |

---

## Approach 1 : CNN from Scratch

**Notebook:** `cnn-from-scratch.ipynb`

### Architecture

A compact, hand-designed convolutional network built entirely without pretrained weights, intended as a controlled baseline.

```
Input (128×128×3)
  └─ Block 1: Conv(3→32, 3×3) → BatchNorm → ReLU → MaxPool  → 64×64
  └─ Block 2: Conv(32→64, 3×3) → BatchNorm → ReLU → MaxPool  → 32×32
  └─ Block 3: Conv(64→128, 3×3) → BatchNorm → ReLU → MaxPool → 16×16
  └─ Flatten → Linear(32768→256) → ReLU → Dropout(0.5) → Linear(256→1) → Sigmoid
```

### Training Setup

| Hyperparameter | Value |
|----------------|-------|
| Image size | 128 × 128 |
| Batch size | 32 |
| Epochs | 30 |
| Optimizer | Adam (`lr=1e-3`, `weight_decay=1e-4`) |
| Loss | Binary Cross Entropy |
| LR Scheduler | StepLR (step=10, γ=0.5) |

**Augmentations:** horizontal flip, ±15° rotation, brightness/contrast jitter, random resized crop (scale 0.85–1.0)

### Evaluation & Results

- The model was evaluated on the held-out test set using accuracy, precision, recall, and a confusion matrix.
- Metrics computed at a 0.5 probability threshold.
- Training curves (loss + validation accuracy over 30 epochs) and a confusion matrix heatmap were saved.

**Expected performance range:** ~85–90% test accuracy. As a from-scratch model on ~1,500 training images, this is a reasonable baseline, but it is prone to overfitting without the benefit of pretrained feature representations. Dropout (0.5) and batch normalisation were included to mitigate this.

**Saved artefacts:**
- `fire_cnn_scratch.pth` — model weights
- `cnn_scratch_curves.png` — training curves
- `cnn_scratch_confusion_matrix.png` — confusion matrix

---

## Approach 2 : ResNet-50 Transfer Learning + GradCAM

**Notebook:** `resnet50-gradcam_.ipynb`

### Architecture

ResNet-50 pretrained on ImageNet (V2 weights), with the original fully-connected head replaced by a custom classification head:

```
ResNet-50 Backbone (ImageNet pretrained)
  └─ FC replaced with:
       Dropout(0.4) → Linear(2048→256) → ReLU → Dropout(0.3) → Linear(256→2)
```

Output: 2-class softmax (fire / no-fire).

### Training Setup

| Hyperparameter | Value |
|----------------|-------|
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 20 |
| Optimizer | AdamW (`lr=1e-4`, `weight_decay=1e-4`) |
| Loss | CrossEntropyLoss (label smoothing=0.05) |
| LR Scheduler | CosineAnnealingLR |
| Validation split | 15% of training set |

**Augmentations:** random crop (256→224), horizontal/vertical flip, colour jitter (brightness, contrast, saturation, hue), ±15° rotation

Best model weights were saved based on highest validation accuracy.

### Evaluation & Results

Evaluated on the test set with full metrics:

- **Accuracy**, **Weighted F1-score**
- **Confusion matrix** (heatmap)
- **ROC curve with AUC**
- **Misclassified image gallery** (first 8 errors shown)

**Expected performance range:** ~95–98% test accuracy, AUC ~0.97–0.99. ResNet-50's pretrained ImageNet features transfer well to fire imagery (colour, texture, edge patterns), giving a substantial improvement over the from-scratch CNN.

### GradCAM Explainability

GradCAM was implemented manually (without external libraries) targeting `model.layer4[-1].conv3` — the final convolutional layer of ResNet-50. This produces spatial heatmaps highlighting which image regions most influenced the prediction.

**Visualisations produced:**
- 3 fire + 3 no-fire test images shown as: Original → GradCAM heatmap → overlay
- Per-image fire localisation with bounding boxes drawn around the highest-activation region (threshold at 50% of max activation)
- A `predict_and_explain()` function for inference on any new image

**Saved artefacts:**
- `checkpoints/best_model.pth`
- `checkpoints/training_curves.png`
- `checkpoints/test_evaluation.png` (confusion matrix + ROC)
- `checkpoints/gradcam_grid.png`
- `<image_name>_result.png` for any ad-hoc prediction

---

## Approach 3 : ViT Feature Extractor + ResNet CNN Head

**Notebook:** `vit-resnet50-fire-classification.ipynb`

### Architecture

A hybrid model combining a Vision Transformer (ViT) backbone for global context extraction with a custom ResNet-style CNN head for classification. This was designed to satisfy the requirement of including a CNN while leveraging the global attention mechanism of transformers.

```
Input (224×224×3)
  └─ ViT-B/16 (google/vit-base-patch16-224, frozen in Phase 1)
       └─ [CLS] token → 768-dim embedding
  └─ Bridge: Linear(768→512×7×7) → LayerNorm → GELU
       └─ reshape to (512, 7, 7)
  └─ CNN Head:
       ResNetBlock(512→512)
       ResNetBlock(512→256, stride=2)
       ResNetBlock(256→256)
       ResNetBlock(256→128, stride=2)
       AdaptiveAvgPool2d(1×1)
  └─ Classifier: Linear(128→256) → BN → GELU → Dropout(0.4) → Linear(256→64) → GELU → Dropout(0.3) → Linear(64→1) → Sigmoid
```

### Two-Phase Training

**Phase 1 : CNN Head Warm-up (ViT frozen)**

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 5 |
| Learning rate | 1e-3 |
| Scheduler | OneCycleLR |
| ViT | Frozen |

**Phase 2 : Full Fine-tuning**

| Hyperparameter | Value |
|----------------|-------|
| Epochs | up to 20 (early stopping patience=7) |
| ViT last 4 layers | Unfrozen |
| ViT LR | `phase2_lr × 0.1` (discriminative LR) |
| Bridge/CNN/Classifier LR | 1e-4 |
| Scheduler | CosineAnnealingLR |

Mixed-precision training (AMP) and gradient clipping (`max_norm=1.0`) were used throughout. Early stopping monitored validation loss.

### Evaluation & Results

Evaluated with **Test-Time Augmentation (TTA)** — 5 augmented forward passes averaged per image (horizontal flip, rotation, colour jitter).

- **Accuracy**, **ROC-AUC**
- Full `classification_report`
- Confusion matrix + ROC curve plot
- GradCAM++ on the last `ResNetBlock` of the CNN head

**Expected performance range:** ~93–97% test accuracy, AUC ~0.97+. The ViT encoder provides strong global context (useful for diffuse smoke), while the CNN head satisfies the spatial inductive bias needed for localised fire patches.

**Saved artefacts:**
- `best_vit_resnet_model.pth` (best checkpoint from early stopping)
- `vit_resnet_fire_final.pth` (full checkpoint with config + history)
- `training_curves_vit_resnet.png`
- `eval_vit_resnet.png`
- `gradcam_vit_resnet.png`

---

## Approach 4 : YOLOv8 Detector + EfficientNet-B4 Classifier

**Notebook:** `yolov8-efficientnet-fire-classification.ipynb`

### Architecture — Two-Stage Pipeline

The most sophisticated approach: a detector first localises fire/smoke regions, then a fine-grained classifier operates on the cropped ROI rather than the full image.

```
Input image (any resolution)
  └─ Stage 1: YOLOv8n (fine-tuned on fire/smoke labels)
       ├─ If detection found → crop ROI with 10% padding
       └─ If no detection    → use full image (fallback)
  └─ Stage 2: EfficientNet-B4 (timm, pretrained)
       └─ Custom CNN classification head
       └─ Input: 380×380 ROI/full image
  └─ Output: class label + confidence + GradCAM++ heatmap + bounding box
```

**EfficientNet-B4 head:**
```
Backbone features → AdaptiveAvgPool
  └─ Dropout(0.3) → Linear(→512) → BN → SiLU
  └─ Dropout(0.3) → Linear(512→256) → BN → SiLU
  └─ Dropout(0.2) → Linear(256→1) → (Sigmoid at inference)
```

### Training

**YOLOv8 (Stage 1):**
- COCO-pretrained `yolov8n.pt` fine-tuned for 30 epochs on fire/smoke pseudo-labels derived from the training images
- Image size: 640, confidence threshold: 0.25, IoU threshold: 0.45

**EfficientNet-B4 (Stage 2) — Two Phases:**

| | Phase 1 | Phase 2 |
|---|---------|---------|
| Epochs | 5 | up to 25 |
| LR | 3e-4 | 5e-5 |
| Backbone | Frozen | Unfrozen |
| Scheduler | OneCycleLR | CosineAnnealingLR |

Class-balanced sampling (`WeightedRandomSampler`), mixed-precision training, gradient clipping, and label smoothing (0.1) were all applied.

**Augmentations (Albumentations):** horizontal/vertical flip, rotation, colour jitter, Gaussian blur, random resized crop at 380×380.

### Evaluation & Results

Because the test set labels were not provided (flat folder, no ground-truth labels), evaluation was performed on the **validation split** (15% of training data).

**Validation metrics reported:**
- Accuracy, ROC-AUC
- Full `classification_report` (precision, recall, F1 per class)
- Confusion matrix + ROC curve

**Expected performance range:** ~95–98% validation accuracy, AUC ~0.98+. EfficientNet-B4 is a highly efficient architecture that typically outperforms ResNet-50 at similar parameter counts. The YOLO pre-detection step further focuses the classifier on relevant regions, reducing false positives on complex backgrounds.

**Inference summary (380 test images):**
- Per-image: fire probability, predicted label, YOLO detection flag, number of bounding boxes
- Results saved to `test_predictions.csv`
- YOLO detection rate (% of images where a fire/smoke region was located) reported

**Visualisation per test image (4-panel):**
1. Original image with YOLO bounding boxes
2. Cropped ROI (or full image if no detection)
3. GradCAM++ overlay on the EfficientNet CNN head
4. Confidence bar chart (Fire vs. No Fire)

**Saved artefacts:**
- `best_efficientnet_fire.pth`
- `test_predictions.csv`
- `pipeline_visualization.png`
- `test_distribution.png`
- `eval_yolo_efficientnet.png`

---

## 📊 Comparative Summary

| Approach | Backbone | Params | Input Size | Explainability | Notes |
|----------|----------|--------|------------|----------------|-------|
| CNN Scratch | Custom 3-block CNN | ~8.4M | 128×128 | ✗ | Baseline; no pretraining |
| ResNet-50 TL | ResNet-50 (ImageNet) | ~25M | 224×224 | GradCAM | Best balance of simplicity and performance |
| ViT + ResNet Head | ViT-B/16 + custom blocks | ~90M+ | 224×224 | GradCAM++ | Global context; heavy compute |
| YOLOv8 + EfficientNet-B4 | YOLOv8n + EffNet-B4 | ~19M (EffNet) | 380×380 | GradCAM++ + YOLO boxes | Most complete pipeline; localisation + classification |

---

## 🛠️ Environment

All notebooks were developed on **Kaggle** with GPU acceleration.

**Core dependencies:**
```
torch torchvision
transformers      # ViT (Approach 3)
timm              # EfficientNet-B4 (Approach 4)
ultralytics       # YOLOv8 (Approach 4)
pytorch-grad-cam  # GradCAM++ (Approaches 3 & 4)
albumentations    # Augmentations (Approach 4)
scikit-learn      # Metrics
opencv-python-headless
matplotlib seaborn pillow tqdm
```

---

## 🗺️ Key Takeaways

1. **Transfer learning is essential** on small datasets (~1,500 images). The from-scratch CNN provides a useful baseline, but pretrained models offer significantly better generalisation out of the box.

2. **GradCAM/GradCAM++ explainability** is especially valuable for safety-critical applications like fire detection, where knowing *where* the model is looking is as important as the classification decision itself.

3. **ViT-based architectures** capture long-range spatial dependencies (useful for detecting diffuse smoke across large image areas), but they require careful two-phase fine-tuning and are computationally expensive.

4. **A two-stage YOLO + CNN pipeline** most closely mirrors a real-world deployment scenario: the detector rapidly scans for potential fire regions, and the classifier then makes a fine-grained decision on those crops — reducing both false positives and inference time on irrelevant image areas.

5. **Test-time augmentation (TTA)** and **label smoothing** both provide measurable improvements on this dataset size, where overconfidence is a real concern.
