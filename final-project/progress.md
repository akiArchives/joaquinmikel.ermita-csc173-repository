# CSC173 Deep Computer Vision Project Progress Report
**Student:** Joaquin Mikel S. Ermita, 2023-0957  
**Date:** 12/15/26

**Repository:** [joaquinmikel.ermita-csc173-repository](https://github.com/akiArchives/joaquinmikel.ermita-csc173-repository)

**Project:** DocRotate — Deep Learning-Based Automatic Document Orientation Detection and Correction Using ResNet18

## 📊 Current Status
| Milestone | Status | Notes |
|---|---|---|
| Dataset Preparation | ✅ Completed | 2,000 images generated from 500 source documents |
| Initial Training | ✅ Completed | Frozen ResNet18 baseline, 5 epochs |
| Baseline Evaluation | ✅ Completed | 74.67% held-out test accuracy |
| Model Fine-tuning | ✅ Completed | Layer4 and classifier fine-tuned for 10 epochs |
| Final Evaluation | ✅ Completed | 94.00% held-out test accuracy |
| Real-world Evaluation | ✅ Completed | Five photographs, three preprocessing methods |
| Interactive Demonstration | ✅ Completed | Google Colab interface verified by student |
| Documentation | ⏳ In Progress | Final README, repository and demonstration recording remaining |

## 1. Dataset Progress
- **Total images:** 2,000, generated from 500 source documents from the Hugging Face dataset `hf-tuner/rvl-cdip-document-classification`.
- **Train/Val/Test split:** 70%/15%/15% (1,400/300/300 images). Source documents were separated before generating rotated variants.
- **Classes implemented:** Four clockwise orientation classes: 0°, 90°, 180°, and 270°. Each class contains 350 training, 75 validation and 75 test images.
- **Preprocessing applied:** Grayscale conversion to three channels, resizing to 224 × 224 pixels, tensor conversion and ImageNet normalization. Training augmentation includes random rotation of up to ±5° and brightness/contrast jitter of 0.2.

**Sample data preview:**

![Dataset Sample](images/training_samples.png)

## 2. Training Progress
The baseline uses an ImageNet-pretrained ResNet18 with a frozen backbone and a four-class linear classifier. The classifier was trained for five epochs using Adam (learning rate 0.001) and cross-entropy loss. Fine-tuning unfroze layer4 and the classifier for ten additional epochs, with learning rates of 0.0001 and 0.001 respectively. Batch size was 32. Training was conducted on a Google Colab T4 GPU. The best checkpoints were selected using validation accuracy.

**Training Curves**

![Baseline training curves](images/baseline_curves.png)

![Fine-tuning training curves](images/finetune_curves.png)

![Validation accuracy comparison](images/validation_comparison.png)

**Current Metrics (final fine-tuning epoch, epoch 10):**

| Metric | Train | Val |
|---|---:|---:|
| Cross-entropy loss | 0.0117 | 0.5512 |
| Accuracy | 99.93% | 88.33% |
| Macro precision | Not recorded | Not recorded |
| Macro recall | Not recorded | Not recorded |

The best fine-tuned checkpoint was obtained at epoch 9 with 88.67% validation accuracy. The best baseline validation accuracy was 67.00% at epoch 4.

**Held-out Test Metrics (best validation checkpoints):**

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| Loss | 0.7171 | 0.2313 |
| Accuracy | 74.67% | 94.00% |
| Macro precision | 77.63% | 94.00% |
| Macro recall | 74.67% | 94.00% |
| Macro F1-score | 74.41% | 94.00% |

Fine-tuning improved held-out accuracy by 19.33 percentage points, increasing correct predictions from 224 to 282 out of 300.

![Confusion matrices](images/confusion_matrices.png)

**Real-world Evaluation:** Five convenience-sampled smartphone photographs were rotated into four orientations and evaluated with three preprocessing methods (60 predictions).

| Method | Correct | Accuracy | Mean confidence |
|---|---:|---:|---:|
| CLAHE | 12/20 | 60% | 71.72% |
| Grayscale | 11/20 | 55% | 68.73% |
| Adaptive thresholding | 10/20 | 50% | 80.21% |

![Real-world preprocessing comparison](images/real_world_comparison.png)

The real-world experiment is exploratory: the four rotations of each photograph are correlated, and five original photographs cannot establish population-level performance. CLAHE was selected as the provisional demonstration default, with manual rotation available to correct errors.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|---|---|---|
| Original dataset loader incompatible with installed datasets library | ✅ Fixed | Used a Parquet-based RVL-CDIP dataset mirror |
| DataLoader worker cleanup warnings | ✅ Mitigated | Set num_workers to 0 |
| Overfitting during fine-tuning | ⚠️ Partially addressed | Applied training augmentation and retained the best validation checkpoint; train/validation gap remains |
| Ambiguous or incorrectly oriented source documents | ⚠️ Limitation | Inspected misclassified examples and retained the original test set; source orientation was not exhaustively verified |
| Domain shift from scans to smartphone photographs | ⚠️ Ongoing | Compared preprocessing methods and added manual correction; camera-specific training remains future work |
| Repeated training on notebook reruns | ✅ Fixed | Added checkpoint restoration and optional training flags |

## 4. Next Steps (Before Final Submission)
- [x] Complete baseline training and fine-tuning.
- [x] Compare baseline and fine-tuned models on held-out data.
- [x] Evaluate smartphone photographs and preprocessing methods.
- [x] Implement and test interactive Google Colab demonstration.
- [ ] Write complete README.md with results and limitations.
- [ ] Organize repository and publish GitHub Pages project page.
- [ ] Record 5-minute demo video.

Future research may investigate camera-specific augmentation, perspective correction, and additional photographed documents. These improvements are outside the current completed training scope.
