# CRC Histopathology Classification Using UniMed-CLIP

## 1. Project Overview

Colorectal cancer (CRC) is one of the major types of cancer, and histopathological image analysis plays an important role in examining tissue characteristics. Classifying histopathology images into different tissue categories can support research into automated medical image analysis.

This project presents a deep learning-based approach for **Colorectal Cancer Histopathology Image Classification using UniMed-CLIP and Multimodal Feature Fusion**.

The proposed approach combines visual representations extracted from histopathology images with text-based similarity features generated from predefined tissue descriptions. These complementary features are passed to a trainable neural network classifier to perform nine-class tissue classification and binary tumor classification.

The project also evaluates a **BioMedCLIP zero-shot baseline** alongside **controlled UniMed-CLIP ablations** (zero-shot, text-similarity-only, and visual-only) on the identical held-out test split, and explores **Grad-CAM** to visualize image regions contributing to classification predictions.

The current repository includes both the **modular Python implementation** and the **Google Colab research notebook**, covering feature extraction, model training, evaluation, and explainability.

---

## 2. Project Objectives

The main objectives of this project are:

- To investigate the use of pretrained medical vision-language models for colorectal histopathology image classification.
- To extract visual features from histopathology images using UniMed-CLIP.
- To generate text embeddings from predefined descriptions of nine histopathological tissue categories.
- To calculate image-text similarity scores and combine them with visual features.
- To develop a multimodal fusion classifier for nine-class classification.
- To perform binary classification by identifying tumor tissue (TUM) against the remaining eight tissue categories.
- To evaluate the proposed approach using standard classification metrics and controlled ablation studies.
- To compare the proposed model with a BioMedCLIP zero-shot baseline.
- To explore Grad-CAM-based visual explainability.

---

## 3. Dataset Description

### NCT-CRC-HE-100K

The project uses a subset of the NCT-CRC-HE-100K colorectal cancer histopathology dataset.

The experimental dataset used in this implementation contains **81,757 histopathology images** distributed across nine tissue classes.

### Nine Tissue Classes

| Class | Description | Images |
|---|---|---:|
| ADI | Adipose tissue | 10,407 |
| BACK | Background tissue | 6,816 |
| DEB | Tissue debris | 11,512 |
| LYM | Lymphocyte-rich tissue | 11,560 |
| MUC | Mucus-producing tissue | 2,542 |
| MUS | Muscle tissue | 8,128 |
| NORM | Normal colonic mucosa | 8,763 |
| STR | Stromal tissue | 8,129 |
| TUM | Tumor tissue | 13,900 |
| **Total** | | **81,757** |

### Dataset Split

The dataset is divided into training, validation, and testing subsets using stratified sampling to preserve class proportions.

The implementation uses `train_test_split` with a random state of 42.

| Subset | Images | Percentage |
|---|---:|---:|
| Training | 57,229 | 70% |
| Validation | 12,264 | 15% |
| Testing | 12,264 | 15% |
| **Total** | **81,757** | **100%** |

The split is performed at the image level. Patient-level separation is not established in the current implementation.

The dataset is not included in this repository. Users must obtain the dataset through an authorized source and configure the dataset directory before running the code.

---

## 4. Proposed Methodology

The proposed methodology combines pretrained visual and text representations to generate multimodal features for classification.

The complete workflow consists of the following stages:

1. Dataset preparation and preprocessing.
2. Loading the pretrained UniMed-CLIP model.
3. Generating text embeddings for the nine tissue classes.
4. Extracting visual features from histopathology images.
5. Calculating image-text similarity scores.
6. Combining visual and similarity features.
7. Training the multimodal fusion classifier.
8. Performing nine-class and binary classification.
9. Evaluating the BioMedCLIP zero-shot baseline and controlled UniMed-CLIP ablations.
10. Generating performance metrics and explainability visualizations.

### 4.1 Image Preprocessing

Histopathology images are loaded and converted into RGB format.

The preprocessing pipeline used for UniMed-CLIP includes:

- Resizing images to 224 × 224 using bicubic interpolation.
- Applying a center crop of 224 × 224.
- Converting images into PyTorch tensors.
- Normalizing image tensors using the following mean and standard deviation values:

**Mean:**

`(0.48145466, 0.4578275, 0.40821073)`

**Standard Deviation:**

`(0.26862954, 0.26130258, 0.27577711)`

The preprocessing pipeline follows the image normalization configuration used by the UniMed-CLIP implementation.

### 4.2 UniMed-CLIP Model

UniMed-CLIP is used as the pretrained vision-language model for extracting image and text representations.

The implementation uses:

- Image architecture: `ViT-B-16-quickgelu`
- Text encoder: `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`
- Model checkpoint: `UzairK/unimed-clip-vit-b16`
- Checkpoint file: `unimed-clip-vit-b16.pt`

The official UniMed-CLIP implementation is loaded from its GitHub repository, and the pretrained checkpoint is obtained from Hugging Face.

The pretrained encoders are kept frozen during multimodal classifier training. The trainable component is the custom fusion classifier.

### 4.3 Text Feature Generation

Nine predefined text descriptions are created, corresponding to the nine histopathological tissue classes:

- **ADI:** Histopathology image of adipose tissue.
- **BACK:** Histopathology image showing background tissue.
- **DEB:** Histopathology image showing tissue debris.
- **LYM:** Histopathology image showing lymphocyte-rich tissue.
- **MUC:** Histopathology image showing mucus-producing tissue.
- **MUS:** Histopathology image showing muscle tissue.
- **NORM:** Histopathology image showing normal colonic mucosa.
- **STR:** Histopathology image showing stromal tissue.
- **TUM:** Histopathology image showing colorectal tumor tissue.

These descriptions are tokenized using the BiomedBERT tokenizer and passed through the UniMed-CLIP text encoder.

The resulting text embeddings are normalized and retained in the same order as the dataset classes.

### 4.4 Visual Feature Extraction

Each preprocessed histopathology image is passed through the pretrained UniMed-CLIP visual encoder.

The encoder generates a **512-dimensional visual embedding** for each image.

The extracted visual features are normalized before calculating image-text similarity scores.

### 4.5 Image-Text Similarity Calculation

The normalized visual embedding is compared with the normalized text embeddings of all nine classes using cosine similarity.

The operation is performed using the dot product between normalized image and text embeddings.

For each image, the model generates nine similarity scores, one for each tissue category.

These scores represent the image-text similarity between the input image and the predefined class descriptions.

### 4.6 Multimodal Feature Fusion

The proposed approach combines two types of information:

- Visual image features: 512 dimensions.
- Text similarity features: 9 dimensions.

The combined feature vector contains:

**512 + 9 = 521 dimensions.**

This 521-dimensional representation is passed to the custom multimodal fusion classifier.

---

## 5. Multimodal Classifier Architecture

A custom neural network is implemented to learn from the combined visual and text similarity features.

### Architecture

| Layer | Configuration |
|---|---|
| Input layer | 521 neurons |
| Fully connected layer 1 | 256 neurons |
| Activation | ReLU |
| Dropout | 0.3 |
| Fully connected layer 2 | 128 neurons |
| Activation | ReLU |
| Dropout | 0.2 |
| Nine-class output head | 9 neurons |
| Binary output head | 2 neurons |

### Classification Heads

The shared feature representation is connected to two separate output heads.

**Nine-Class Classification Head**

Predicts one of the following nine tissue categories:

ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, and TUM.

**Binary Classification Head**

Performs binary classification using two categories:

- Non-Tumor: ADI, BACK, DEB, LYM, MUC, MUS, NORM, and STR.
- Tumor: TUM.

Both classification tasks are trained through the same shared fusion network.

---

## 6. Model Training

The multimodal classifier is trained using the visual and text similarity features extracted from the training dataset.

The pretrained UniMed-CLIP encoders remain frozen during this process.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 512 |
| Maximum epochs | 20 |
| Nine-class loss | Weighted Cross-Entropy Loss |
| Binary loss | Weighted Cross-Entropy Loss |
| Activation | ReLU |
| Dropout rates | 0.3 and 0.2 |
| CPU training time (cached features) | 52.04 seconds |

### Loss Function

Two weighted cross-entropy loss functions are used:

- Nine-class classification loss.
- Binary classification loss.

The total training loss is calculated as:

`Total Loss = Nine-Class Loss + Binary Loss`

Class weights are calculated from the training data to account for differences in class distribution.

### Model Checkpoint Selection

After each epoch, the model is evaluated using the validation dataset.

The validation macro-F1 scores of the nine-class and binary classification tasks are averaged to calculate the checkpoint selection score.

The best-performing checkpoint is saved based on this average validation macro-F1 score.

Training history is also stored for subsequent performance analysis.

---

## 7. Binary Classification Strategy

In addition to nine-class classification, the project performs a separate binary classification task.

The tumor category is assigned the positive label:

- TUM = 1
- Remaining eight classes = 0

The binary classifier uses the second output head of the multimodal network.

This allows the model to learn both detailed tissue categorization and the broader tumor-versus-non-tumor classification task.

---

## 8. BioMedCLIP Zero-Shot Baseline

BioMedCLIP is used as a baseline model to evaluate zero-shot classification performance.

The implementation uses the pretrained model:

`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`

The same nine tissue descriptions are used to generate text embeddings.

The BioMedCLIP model extracts image and text features, calculates image-text similarity scores, and selects the class with the highest similarity.

Unlike the proposed method, this baseline uses zero-shot classification without training the custom multimodal fusion classifier on the project training features.

The baseline is evaluated on the test dataset for both nine-class and binary classification.

---

## 9. Model Evaluation

The proposed model, ablation variants, and baseline are evaluated using the held-out test dataset (12,264 patches).

The implementation calculates and analyzes the following metrics:

- Accuracy
- Precision
- Recall
- Macro-F1 score
- Weighted-F1 score
- ROC-AUC score

Additional evaluation outputs include:

- Nine-class confusion matrix.
- Binary confusion matrix.
- Classification reports.
- Nine-class ROC curves.
- Binary ROC curve.
- Per-class ROC-AUC scores.
- Training and validation performance graphs.

For the nine-class task, ROC-AUC is calculated using a one-vs-rest strategy.

For the binary task, ROC-AUC is calculated using the predicted tumor probability.

---

## 10. Experimental Results

The following values are recorded on the held-out test set of **12,264 histopathology patches**.

### 10.1 Nine-Class Classification

| Metric | BioMedCLIP Zero-Shot | Proposed UniMed-CLIP Fusion |
|---|---:|---:|
| Accuracy | 35.27% | 97.89% |
| Macro Precision | 46.66% | 97.49% |
| Macro Recall | 35.30% | 97.88% |
| Macro-F1 | 35.29% | 97.68% |
| Weighted-F1 | 37.09% | 97.89% |
| ROC-AUC | Not reported | 99.94% |

### 10.2 Binary Classification

| Metric | BioMedCLIP Zero-Shot | Proposed UniMed-CLIP Fusion |
|---|---:|---:|
| Accuracy | 84.17% | 99.00% |
| Macro Precision | 71.60% | 97.57% |
| Macro Recall | 63.69% | 98.96% |
| Positive-Class (TUM) Precision | -- | 95.37% |
| Positive-Class (TUM) Recall | -- | 98.90% |
| Macro-F1 | 66.05% | 98.25% |
| Weighted-F1 | 82.42% | 99.00% |
| ROC-AUC | Not reported | 99.90% |

### 10.3 Controlled Ablation Study

| Model / Feature Variant | 9-Class Acc. | 9-Class Macro-F1 | 9-Class AUC | Binary Acc. | Binary Macro-F1 | TUM Recall | Train Time (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BioMedCLIP Zero-Shot | 35.27% | 35.29% | -- | 84.17% | 66.05% | -- | -- |
| UniMed-CLIP Zero-Shot | 48.89% | 46.44% | 83.86% | 91.20% | 84.05% | 71.27% | -- |
| UniMed-CLIP Text-Sim Only (9) + MLP | 81.86% | 78.39% | 97.85% | 93.14% | 88.97% | 93.00% | 38.48 s |
| UniMed-CLIP Visual Only (512) + MLP | **97.92%** | 97.67% | **99.94%** | **99.05%** | **98.34%** | 98.56% | 50.67 s |
| **UniMed-CLIP Fusion (521) + MLP (Proposed)** | 97.89% | **97.68%** | **99.94%** | 99.00% | 98.25% | **98.90%** | 52.04 s |

**Note:** The BioMedCLIP zero-shot baseline comparison is based on hard class predictions; ROC-AUC is therefore not reported for that baseline. These are experimental results from the current implementation and are not an independent clinical validation.

---

## 11. Explainability Using Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) is explored to visualize image regions contributing to the nine-class model prediction.

The implementation uses the final transformer block of the UniMed-CLIP visual encoder:

`unimed_model.visual.transformer.resblocks[-1].ln_1`

The Vision Transformer output contains a classification token and spatial patch tokens.

For visualization:

1. The classification token is removed.
2. The remaining 196 patch tokens are selected.
3. The patch tokens are reshaped into a 14 × 14 spatial feature map.
4. Grad-CAM generates a class-specific activation heatmap.
5. The heatmap is overlaid on the original histopathology image.

This visualization helps inspect which image regions contribute to the predicted nine-class category.

Grad-CAM is used as an explainability technique and does not establish clinical interpretability or diagnostic reliability.

---

## 12. Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning implementation and classifier training |
| UniMed-CLIP | Pretrained vision-language feature extraction |
| BioMedCLIP | Zero-shot baseline evaluation |
| BiomedBERT | Text encoder used by UniMed-CLIP |
| Hugging Face Hub | Pretrained checkpoint download |
| Transformers | Tokenization and text model support |
| OpenCLIP | Model loading and vision-language operations |
| Scikit-learn | Dataset splitting and evaluation metrics |
| NumPy | Numerical operations |
| Pandas | Dataset organization and analysis |
| Matplotlib | Graph generation |
| Seaborn | Confusion matrix visualization |
| Pillow | Histopathology image loading and processing |
| Grad-CAM | Model explainability |

---

## 13. Repository Structure

The repository organizes the modular Python implementation, research notebook, generated outputs, and supporting documentation.

```text
CRC-Histopathology-Classification/
│
├── main.py                              # CLI execution entry point
├── config.py                            # Paths, prompts, and hyperparameters
├── data_loader.py                       # Stratified 70/15/15 split and Dataset loader
├── model.py                             # Official UniMed-CLIP loader and Fusion MLP
├── engine.py                            # Feature extraction and training/validation loop
├── evaluation.py                        # Metrics, confusion matrices, and ROC curves
├── explainability.py                    # ViT-B/16 Grad-CAM (14x14 patch reshape)
├── utils.py                             # Seeding, feature I/O, and plotting helpers
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Excludes datasets and large feature tensors
├── README.md                            # Project documentation
├── CRC_Histopathology_UniMedCLIP.ipynb  # Complete Google Colab research notebook
│
├── research_output_images/
│   ├── classwise_dataset_distribution.png
│   ├── dataset_split.png
│   ├── proposed_architecture.png
│   ├── training_validation_loss_graph.png
│   ├── nine_class_accuracy_graph.png
│   ├── binary_accuracy_graph.png
│   ├── nine_class_confusion_matrix.png
│   ├── binary_confusion_matrix.png
│   ├── nine_class_roc_curve.png
│   ├── binary_roc_curve.png
│   ├── model_performance_comparison.png
│   └── gradcam_sample.png
│
└── diagrams/
    ├── use_case_diagram.png
    ├── sequence_diagram.png
    └── activity_diagram.png
```

---

## 14. Results and Visualizations

This section presents the dataset distribution, model architecture, training performance, classification results, model comparison, and Grad-CAM visualizations generated during the experiments.

### 14.1 Dataset Analysis

**Class-wise Dataset Distribution**

![Class-wise Dataset Distribution](research_output_images/classwise_dataset_distribution.png)

**Dataset Split**

![Dataset Split](research_output_images/dataset_split.png)

### 14.2 Proposed Model Architecture

![Proposed Architecture](research_output_images/proposed_architecture.png)

### 14.3 Training Performance

**Training and Validation Loss**

![Training and Validation Loss](research_output_images/training_validation_loss_graph.png)

**Nine-Class Accuracy**

![Nine-Class Accuracy](research_output_images/nine_class_accuracy_graph.png)

**Binary Classification Accuracy**

![Binary Accuracy](research_output_images/binary_accuracy_graph.png)

### 14.4 Classification Results

**Nine-Class Confusion Matrix**

![Nine-Class Confusion Matrix](research_output_images/nine_class_confusion_matrix.png)

**Binary Confusion Matrix**

![Binary Confusion Matrix](research_output_images/binary_confusion_matrix.png)

### 14.5 ROC Curve Analysis

**Nine-Class ROC Curve**

![Nine-Class ROC Curve](research_output_images/nine_class_roc_curve.png)

**Binary ROC Curve**

![Binary ROC Curve](research_output_images/binary_roc_curve.png)

### 14.6 Model Performance Comparison

![Model Performance Comparison](research_output_images/model_performance_comparison.png)

### 14.7 Explainability Using Grad-CAM

**Grad-CAM Sample Visualization**

![Grad-CAM Sample](research_output_images/gradcam_sample.png)

---

## 15. Workflow and Execution

### 15.1 End-to-End Pipeline Workflow

```mermaid
flowchart TD
    A[NCT-CRC-HE-100K Dataset<br/>81,757 Patches] --> B[data_loader.py<br/>70/15/15 Stratified Split & 224x224 Preprocessing]
    B --> C[model.py<br/>Frozen UniMed-CLIP ViT-B-16 & BiomedBERT]
    C --> D[engine.py — Extraction<br/>512-dim Visual + 9-dim Text Similarities = 521-dim]
    D --> E[engine.py — Training<br/>Dual-Head MLP · AdamW · 20 Epochs · Weighted CE]
    E --> F[evaluation.py<br/>9-Class & Binary Metrics, Confusion Matrices, ROC Curves]
    E --> G[explainability.py<br/>ViT-B/16 Grad-CAM · 14x14 Patch Reshape]
```

---

## 16. Current Project Status

**Status: Modular Implementation & Research Evaluation Completed**

The current repository includes:

- Modular Python source code (`main.py`, `config.py`, `data_loader.py`, `model.py`, `engine.py`, `evaluation.py`, `explainability.py`, `utils.py`).
- End-to-end Google Colab research notebook (`CRC_Histopathology_UniMedCLIP.ipynb`).
- Pretrained UniMed-CLIP integration and multimodal feature fusion.
- Nine-class and binary classification with controlled ablation studies.
- BioMedCLIP zero-shot baseline comparison.
- Performance visualizations, confusion matrices, ROC curves, and Grad-CAM explainability.

---

## 17. Limitations and Future Scope

### Current Limitations

- The experiments use an 81,757-image subset of the NCT-CRC-HE-100K dataset.
- The dataset split is image-level, not patient-level.
- External clinical validation has not been performed.
- The current experimental results should not be interpreted as clinical diagnostic performance.
- The pretrained encoders are frozen; the custom multimodal classifier is the trainable component.

### Future Scope

- External validation using independent datasets (such as CRC-VAL-HE-7K).
- Patient-level data separation where appropriate metadata is available.
- Additional robustness and generalization experiments across staining and scanner shifts.
- Further analysis of class-wise performance and explainability with qualified pathologists.
- Preparation and publication of the associated research paper.

---

## 18. Disclaimer

This repository is intended for academic and research purposes only.

The proposed system is an experimental histopathology image classification approach. It has not been clinically validated and must not be used as a substitute for professional medical examination, diagnosis, or treatment.

The dataset and pretrained model are subject to their respective original licenses and usage conditions. Users must verify those conditions before downloading, using, or redistributing the resources.

---

## 19. Acknowledgement

This project uses pretrained vision-language models and publicly available research resources, including UniMed-CLIP, BioMedCLIP, and the NCT-CRC-HE-100K histopathology dataset.

The original authors and maintainers of these resources are acknowledged for making their research contributions available to the research community.
