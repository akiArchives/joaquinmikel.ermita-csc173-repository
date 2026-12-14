# DocRotate: Deep Learning-Based Automatic Document Orientation Detection and Correction Using ResNet18

**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** Joaquin Mikel S. Ermita, 2023-0957  
**Semester:** 2026-2027 1st Semester

[![Python](https://img.shields.io/badge/Python-3-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)](https://pytorch.org)

## Abstract

Incorrectly oriented document images can make digital records difficult to read and introduce additional work when preparing files for archiving or optical character recognition. DocRotate investigates automatic document orientation classification using transfer learning with ResNet18. A subset of 500 source documents from a Hugging Face mirror of RVL-CDIP was transformed into 2,000 images representing four cardinal orientations. Source documents were separated into training, validation, and test sets before rotation. An ImageNet-pretrained ResNet18 with a frozen backbone was used as the baseline, followed by partial fine-tuning of its final residual stage and classification head. The baseline achieved 74.67% held-out test accuracy, while the fine-tuned model achieved 94.00% accuracy and 94.00% macro F1-score. An exploratory evaluation on five smartphone photographs compared grayscale conversion, contrast-limited adaptive histogram equalization (CLAHE), and adaptive thresholding. CLAHE achieved the highest accuracy of 60%, revealing a substantial generalization gap between scanned and camera-captured documents. An interactive Google Colab demonstration integrates orientation prediction, image correction, optional manual adjustment, black-and-white conversion, and image export. The results demonstrate the benefits of partial fine-tuning while identifying camera-specific training and improved preprocessing as important directions for future work.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction

### Problem Statement
Students, faculty, and administrative personnel in Iligan City frequently handle digital copies of academic and administrative documents. Images captured or scanned in the wrong orientation require manual correction before reading or further processing. DocRotate addresses the four cardinal rotations of document images using a learned classifier rather than relying on a fixed text-layout rule. It is a prototype for orientation correction, not a complete document scanner or OCR system.

### Objectives
- Train a four-class document orientation classifier using transfer learning.
- Compare frozen-feature extraction with partial fine-tuning, targeting at least 90% held-out accuracy.
- Evaluate three preprocessing methods on smartphone photographs.
- Demonstrate automatic correction, manual adjustment, and image export in Google Colab.

<!-- Add a problem illustration or GIF here if available. -->

## Related Work
RVL-CDIP was introduced in work on deep convolutional networks for document image classification [1]. Its document categories provide diverse layouts from which synthetic orientation labels can be generated. ResNet introduces residual connections to facilitate deep network training [2]. ImageNet provides a large-scale source of visual training data [3], enabling pretrained feature extraction for downstream tasks. CLAHE improves local contrast while limiting amplification [4].

Unlike the original RVL-CDIP document-type task, this project predicts cardinal orientation. Its contribution is a small controlled comparison of frozen and partially fine-tuned ResNet18 models, together with an exploratory comparison of preprocessing on camera images. It does not claim a novel neural architecture or state-of-the-art performance.

## Methodology

### Dataset
Source: [RVL-CDIP Hugging Face mirror](https://huggingface.co/datasets/hf-tuner/rvl-cdip-document-classification) [5]. Selected source document categories were sampled using streaming and seed 42. Validation documents came from the source training split; test documents came from the source test split. Each source image was assumed upright and rotated clockwise by 0°, 90°, 180°, and 270°.

| Split | Source documents | Images per class | Total images |
|---|---:|---:|---:|
| Training | 350 | 350 | 1,400 |
| Validation | 75 | 75 | 300 |
| Test | 75 | 75 | 300 |
| Total | 500 | 500 | 2,000 |

The split is 70/15/15. Separating originals before rotation prevents variants of the same selected original from crossing splits. Near-duplicate source documents were not independently audited. Source orientation was not exhaustively verified.

![Training samples](images/training_samples.png)

Training transforms: three-channel grayscale, 224 × 224 resize, random rotation up to ±5°, brightness and contrast jitter (0.2), tensor conversion and ImageNet normalization. Evaluation uses the same deterministic transforms without random augmentation.

### Architecture

```mermaid
flowchart TD
 A[Document image] --> B[Optional photo preprocessing]
 B --> C[Grayscale 3 channels / resize 224 x 224 / normalize]
 C --> D[ResNet18 stem and residual layers 1–4]
 D --> E[Global average pooling: 512 features]
 E --> F[Linear classifier: 4 logits]
 F --> G[Softmax and predicted clockwise angle]
 G --> H[Undo rotation on original image]
 H --> I[Optional manual adjustment and output conversion]
```

The backbone is ImageNet-pretrained ResNet18. Its original classification head is replaced by a linear layer with 512 inputs and four outputs. The model has 11,178,564 parameters, with 2,052 trainable parameters during baseline training. Fine-tuning unfreezes layer4 and the classifier. Class index order from ImageFolder is `0, 180, 270, 90`; the checkpoint stores this mapping.

| Parameter | Baseline | Fine-tuned |
|---|---|---|
| Batch size | 32 | 32 |
| Epochs | 5 | 10 additional |
| Learning rate | 0.001 (head) | 0.0001 (layer4), 0.001 (head) |
| Optimizer | Adam | Adam |
| Loss | Cross-entropy | Cross-entropy |
| Scheduler | None | ReduceLROnPlateau, factor 0.5, patience 2 |
| Checkpoint selection | Best validation accuracy | Best validation accuracy |
| Hardware | Colab T4 GPU | Colab T4 GPU |

### Training Code Snippet

The following condensed excerpt illustrates the two training configurations; the full training loops and checkpoint handling are in the notebook.

```python
import torch.nn as nn
import torch.optim as optim
from torchvision import models

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, 4)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
# Train baseline for five epochs; restore best validation checkpoint.

for p in model.parameters():
    p.requires_grad = False
for p in model.layer4.parameters():
    p.requires_grad = True
for p in model.fc.parameters():
    p.requires_grad = True
optimizer = optim.Adam([
    {'params': model.layer4.parameters(), 'lr': 0.0001},
    {'params': model.fc.parameters(), 'lr': 0.001},
])
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=2)
# Fine-tune for ten epochs; select best validation checkpoint.
```

## Experiments & Results

### Metrics
Accuracy and macro-averaged precision, recall and F1 are used because this is image classification rather than object detection. Results below are from the selected validation checkpoints evaluated on the 300-image held-out test set.

| Model | Best validation accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 | Inference time (ms/image) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 67.00% | 74.67% | 77.63% | 74.67% | 74.41% | 1.219 |
| **Fine-tuned** | **88.67%** | **94.00%** | **94.00%** | **94.00%** | **94.00%** | 1.218 |

Inference time is measured as batched model forward-pass time per image on the experimental GPU, not end-to-end application latency. Test loss decreased from 0.7171 to 0.2313. Correct classifications increased from 224 to 282 out of 300, a 19.33 percentage-point accuracy improvement. Baseline training took approximately 2.45 minutes and fine-tuning 5.43 minutes.

![Baseline training curves](images/baseline_curves.png)
![Fine-tuning training curves](images/finetune_curves.png)
![Validation comparison](images/validation_comparison.png)
![Confusion matrices](images/confusion_matrices.png)

The best fine-tuned checkpoint was epoch 9. At epoch 10, training accuracy reached 99.93% while validation accuracy was 88.33%, indicating overfitting. The held-out test set is a separate sample and its higher accuracy does not eliminate this concern.

### Real-world evaluation
Five convenience-sampled smartphone document photographs were rotated into four cardinal orientations. Each of the 20 resulting inputs was evaluated with three preprocessing methods, yielding 60 predictions.

| Method | Correct | Accuracy | Mean confidence |
|---|---:|---:|---:|
| CLAHE | 12/20 | 60% | 71.72% |
| Grayscale | 11/20 | 55% | 68.73% |
| Adaptive thresholding | 10/20 | 50% | 80.21% |

![Real-world comparison](images/real_world_comparison.png)

CLAHE uses clip limit 2.0 and an 8 × 8 tile grid. Adaptive Gaussian thresholding uses block size 31 and C=10. CLAHE is the provisional demo default, selected on this small exploratory sample rather than independently validated. The four rotations of each photograph are correlated, so these results do not establish population-level accuracy.

### Demo
The interactive Colab prototype supports image upload, preprocessing selection, predicted orientation and confidence, automatic rotation correction, optional manual rotation, original-color/grayscale/black-and-white output, and PNG download. It preserves original image resolution when correcting cardinal rotations. It does not perform perspective rectification or OCR.

<!-- Record and add demo/docrotate.gif and demo/CSC173_Ermita_Final.mp4 (or a hosted video link) before submission. -->

## Discussion
- **Strengths:** Balanced orientation classes, source-level split, transfer learning comparison, and practical interactive correction.
- **Limitations:** Overfitting, possible source orientation label noise, small dataset subset, and domain shift. Smartphone photographs can contain shadows, perspective distortion and distracting backgrounds absent from many scans.
- **Insights:** Partial fine-tuning improved held-out performance substantially. Adaptive thresholding had the highest mean confidence but lowest photo accuracy, showing that confidence is not a guarantee of correctness. No augmentation ablation was performed, so its independent contribution is unknown.

![Misclassified samples](images/misclassified_samples.png)

## Ethical Considerations
- **Bias:** The selected scanned documents may not represent local languages, layouts, handwriting, or camera conditions equally well.
- **Privacy:** Documents may contain personal or confidential information. Avoid uploading sensitive records to Colab or publishing identifiable samples without permission. Review dataset terms before redistributing source images.
- **Misuse and reliability:** Incorrect orientation predictions may affect downstream reading or OCR. Users should visually verify results and use manual correction when needed. This prototype is not intended for unattended high-stakes processing.

## Conclusion
DocRotate achieved 94.00% held-out classification accuracy, improving on the frozen baseline by 19.33 percentage points. The interactive notebook demonstrates automatic correction and export, but the best exploratory photo accuracy of 60% highlights limited real-world generalization. Future work should investigate camera-specific augmentation and training data, perspective correction, and a larger independent photograph evaluation.

## Installation

### Google Colab (recommended)
1. Clone or download the project repository and open `DocRotate_Training.ipynb` in Google Colab. Select a GPU runtime.
2. Mount Google Drive as prompted. Install dependencies using the notebook setup cell or the requirements below.
3. For checkpoint reuse, place `dataset.zip`, `models/baseline.pth`, `models/docrotate.pth`, `results/baseline_history.json`, and `results/finetune_history.json` under `MyDrive/DocRotate/`. These files must be supplied separately if not included in the repository.
4. Keep `REBUILD_DATASET`, `TRAIN_BASELINE`, and `TRAIN_FINETUNE` false to reuse the artifacts. If they are unavailable, enable the corresponding rebuild/training flags and run in order. Set `RUN_PHOTO_DEMO=False` to skip the optional initial photo experiment.
5. Run the notebook cells. In the final interactive demonstration section, upload an image, choose preprocessing and output format, and click Correct Orientation. Visually verify the output before downloading.

The repository should contain the latest notebook including the multi-document evaluation and interactive demonstration, not just the earlier cleaned version.

Suggested `requirements.txt` (minimum versions not experimentally pinned):

```text
torch
torchvision
datasets
numpy
pandas
matplotlib
scikit-learn
Pillow
opencv-python-headless
tqdm
ipywidgets
```

Colab provides its own `google.colab` module. A standalone local application is not required to run this demonstration.

## References
1. Harley, A. W., Ufkes, A., & Derpanis, K. G. (2015). Evaluation of deep convolutional nets for document image classification and retrieval. ICDAR. https://doi.org/10.1109/ICDAR.2015.7333910
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR. https://arxiv.org/abs/1512.03385
3. Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. CVPR. https://doi.org/10.1109/CVPR.2009.5206848
4. Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. Graphics Gems IV, 474–485.
5. Hugging Face. RVL-CDIP document classification dataset mirror. https://huggingface.co/datasets/hf-tuner/rvl-cdip-document-classification
6. Torchvision. ResNet18 documentation. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

## GitHub Pages
Project site: [DocRotate](https://akiarchives.github.io/DocRotate/)
