# CSC173 Deep Computer Vision Project Proposal
**Student:** Joaquin Mikel S. Ermita, 2023-0957  
**Date:** 12/15/26

## 1. Project Title
DocRotate: Deep Learning-Based Automatic Document Orientation Detection and Correction Using ResNet18

## 2. Problem Statement
Document photographs and scanned images are sometimes captured in incorrect orientations, making them difficult to read and requiring manual rotation. This is particularly relevant to students and office personnel who frequently digitize academic materials, forms, and administrative documents using smartphones. DocRotate aims to automatically identify document orientation using a deep learning image classifier and correct it through image rotation. The system also provides optional grayscale and black-and-white conversion to support document readability.

## 3. Objectives
- Develop and train a deep learning model to classify documents into four cardinal orientations, targeting at least 90% held-out test accuracy.
- Implement a complete pipeline for dataset preparation, preprocessing, training, validation, and evaluation.
- Compare a frozen-feature baseline and a partially fine-tuned ResNet18 using accuracy, macro precision, recall, and F1-score.
- Evaluate the model on smartphone-captured documents and compare grayscale, CLAHE, and adaptive thresholding.
- Implement an interactive Google Colab demonstration for automatic correction, manual adjustment, and image export.

## 4. Dataset Plan
- **Source:** [RVL-CDIP document classification dataset (Hugging Face)](https://huggingface.co/datasets/hf-tuner/rvl-cdip-document-classification).
- **Expected size:** 500 original document images, expanded to 2,000 labeled images through cardinal rotations.
- **Classes:** 0°, 90°, 180°, and 270° clockwise orientation.
- **Acquisition:** Stream selected document categories from the public dataset, convert images to grayscale, and generate four rotated variants per original image. Split original documents before generating rotations to prevent leakage between splits.
- **Split:** 1,400 training, 300 validation, and 300 test images (70/15/15).
- **Additional evaluation:** Five smartphone-captured document photographs, each tested at four orientations using three preprocessing methods.

## 5. Technical Approach

### Architecture Sketch

```text
Input document image
        |
Grayscale conversion / optional enhancement
        |
Resize (224 x 224), tensor conversion, normalization
        |
Pretrained ResNet18 feature extractor
        |
Fully connected layer (512 -> 4)
        |
Softmax probabilities / predicted orientation
        |
Inverse rotation of original image
        |
Corrected document / optional black-and-white output
```

- **Model:** ImageNet-pretrained ResNet18 with a four-class classification head. Train the classification head as a baseline, then fine-tune the final residual block and classification head.
- **Framework:** PyTorch, Torchvision, OpenCV, Pillow, and scikit-learn.
- **Hardware:** Google Colab with NVIDIA T4 GPU.
- **Training:** Cross-entropy loss, Adam optimizer, batch size 32, five baseline epochs and ten fine-tuning epochs. Select checkpoints using validation accuracy.
- **Evaluation:** Accuracy, macro precision, macro recall, macro F1-score, confusion matrices, and exploratory real-world testing.

## 6. Expected Challenges & Mitigations

| Challenge | Proposed mitigation |
|---|---|
| Limited training data | Transfer learning and augmentation using small rotations and brightness/contrast adjustments. |
| Overfitting | Partial fine-tuning, validation monitoring, and best-checkpoint selection. |
| Differences between scanned and photographed documents | Compare preprocessing methods on smartphone photographs and document generalization limitations. |
| Ambiguous or incorrectly oriented source documents | Inspect samples and analyze misclassifications; acknowledge possible label noise. |
| Incorrect orientation predictions | Provide manual rotation adjustment and visual verification in the interactive demonstration. |
| Limited computational resources | Use a lightweight ResNet18 architecture, Google Colab GPU, and saved checkpoints. |
