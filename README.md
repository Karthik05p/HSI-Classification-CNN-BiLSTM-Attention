# HSI-Classification-CNN-BiLSTM-Attention
Deep Learning-based Hyperspectral Image Classification using CNN–BiLSTM–Attention architecture, evaluated on Pavia University and KSC datasets. Includes spatial–spectral feature extraction, model implementation, performance metrics, visualizations, and research documentation using Python and PyTorch.


# Hyperspectral Image Classification Using CNN–BiLSTM–Attention

## Overview

This project explores deep learning techniques for Hyperspectral Image (HSI) Classification using a hybrid CNN–BiLSTM–Attention architecture.

Hyperspectral images contain rich spectral information across multiple wavelength bands. Extracting meaningful spatial and spectral features from this high-dimensional data is important for accurately identifying different land-cover categories.

This project implements and evaluates deep learning approaches on two benchmark hyperspectral datasets:

- Pavia University
- Kennedy Space Center (KSC)

The primary model combines residual 3D Convolutional Neural Networks, Squeeze-and-Excitation (SE) blocks, Bidirectional Long Short-Term Memory (BiLSTM), and an Attention mechanism.

## Project Objectives

- Perform preprocessing and dimensionality reduction of hyperspectral data.
- Extract spatial and spectral features using 3D CNN layers.
- Capture sequential dependencies using BiLSTM.
- Apply attention-based feature aggregation.
- Classify hyperspectral image patches into land-cover categories.
- Evaluate the model using multiple classification metrics.
- Compare experimental results across Pavia University and KSC datasets.

## Proposed Architecture

The proposed model follows this pipeline:

1. **Hyperspectral Input:** Load hyperspectral image data and corresponding ground-truth labels.
2. **Preprocessing:** Prepare the image data using PCA-based dimensionality reduction and spatial patch extraction.
3. **Residual 3D CNN:** Extract spatial–spectral features using residual convolutional blocks.
4. **Squeeze-and-Excitation:** Recalibrate feature channels based on their importance.
5. **BiLSTM:** Learn bidirectional sequential dependencies from extracted features.
6. **Attention Mechanism:** Compute attention weights and generate a weighted feature representation.
7. **Classification:** Predict the land-cover category using fully connected layers.

## Datasets

| Dataset | Number of Classes |
|---|---:|
| Pavia University | 9 |
| Kennedy Space Center | 13 |

The repository includes the hyperspectral image files and their corresponding ground-truth label files.

## Model Performance

The following results are recorded from the current experimental notebooks.

### Pavia University

| Metric | Result |
|---|---:|
| Overall Accuracy | 98.68% |
| Average Accuracy | 97.94% |
| Macro Precision | 98.08% |
| Macro Recall | 97.94% |
| Macro F1-score | 98.00% |
| Cohen's Kappa | 0.9825 |

### Kennedy Space Center (KSC)

| Metric | Result |
|---|---:|
| Overall Accuracy | 94.46% |
| Average Accuracy | 91.25% |
| Macro Precision | 91.77% |
| Macro Recall | 91.25% |
| Macro F1-score | 91.37% |
| Cohen's Kappa | 0.9382 |

*These are results from the current experimental runs, not a controlled comparison between datasets. Performance depends on the preprocessing and data-splitting protocol.*

## Technologies and Libraries

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- SciPy

## Repository Contents

- **CNN-BiLSTM-Attention Model:** Main Python model implementation and dataset files.
- **DeepLearning--main:** Main experimental notebooks, including preprocessing, baseline, Pavia University, and KSC experiments.
- **Spectral Transformer Model:** Separate spectral-transformer notebook.
- **hsi_figures:** Extracted Pavia University result visualizations.
- **KSC pics:** KSC result visualizations.
- **pjt:** Research-paper source, supporting documents, and experimental files.

## Experimental Visualizations

The project includes:

- Training and validation accuracy curves.
- Training and validation loss curves.
- Confusion matrices.
- Normalized confusion matrix.
- Class-wise accuracy plots.
- t-SNE feature visualizations.
- Hyperspectral image sample visualizations.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Hyperspectral-Image-Classification.git
cd Hyperspectral-Image-Classification
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy torch tqdm jupyter
```

### 4. Run the Notebooks

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the relevant preprocessing or model notebook and configure the dataset paths before execution.

**Note:** The standalone Python implementation expects preprocessed `train.npz`, `validation.npz`, and `test.npz` files. These need to be generated using the preprocessing workflow and placed in the configured data directory.

## Future Improvements

- Perform controlled comparisons with additional baseline architectures.
- Conduct ablation studies for CNN, BiLSTM, and attention components.
- Evaluate generalization using spatially independent train and test splits.
- Explore transformer-based hyperspectral feature extraction.
- Improve computational efficiency and model generalization.
- Evaluate performance across additional hyperspectral datasets.
