# Acoustic Uroflowmetry & Diagnostic Prediction Algorithms

A deep learning and machine learning pipeline for non-invasive, sound-based uroflowmetry curve reconstruction and lower urinary tract symptom (LUTS) diagnostic classification.

## Overview

Conventional uroflowmetry requires specialized clinical equipment and can suffer from patient performance anxiety. This repository provides algorithms to reconstruct continuous urinary flow rate curves directly from voiding acoustic recordings captured on standard mobile devices, extract clinical uroflowmetry parameters, and classify voiding patterns as healthy or pathological.

## Methodology & Architecture

The pipeline operates in three primary stages:

1. **Acoustic-to-Uroflow Curve Reconstruction (`UroflowNet`)**
   * **Architecture:** A Convolutional Neural Network (CNN) encoder paired with a Bidirectional Long Short-Term Memory (BiLSTM) sequence modeling decoder.
   * **Function:** Maps acoustic features extracted from voiding audio into continuous time-series urinary flow curves.
   * **Loss Function:** Custom multi-task loss (`UroflowMultiTaskLoss`) optimizing both temporal curve shape and clinical parameter accuracy.

2. **Clinical Parameter Extraction**
   * Extracts key diagnostic metrics from the reconstructed uroflowmetry curves:
     * **\(Q_{\max}\):** Maximum urinary flow rate (mL/s)
     * **\(Q_{\text{avg}}\):** Average urinary flow rate (mL/s)
     * **\(VV\):** Voided volume (mL)
     * **\(T_{\text{flow}}\):** Total flow duration (s)

3. **Pathological Classification**
   * **Model:** Random Forest classifier trained on the extracted clinical parameters.
   * **Performance:** Evaluated via 5-fold stratified cross-validation, achieving **76.4% overall accuracy** and **0.809 recall** for identifying pathological voiding patterns.

## Repository Structure

*[Update this tree to match your actual files and directories]*

```text
Uroflow-prediction-algorithms/
├── data/                   # Data loading, preprocessing, and acoustic feature extraction scripts
├── models/                 # PyTorch/TensorFlow model definitions (CNN-BiLSTM, UroflowNet)
├── classifiers/            # Random Forest training and cross-validation pipelines
├── utils/                  # Custom loss functions, clinical parameter extraction, and metrics
├── train.py                # Main training script for curve reconstruction
├── evaluate.py             # Evaluation and visualization scripts
├── requirements.txt        # Python dependencies
└── README.md
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Uroflow-prediction-algorithms
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

*[Update the script names and CLI arguments below to match your codebase]*

### 1. Training the Curve Reconstruction Model
```bash
python train.py --data_dir ./data/processed --epochs 100 --batch_size 32
```

### 2. Extracting Parameters & Running Classification
```bash
python evaluate.py --checkpoint ./checkpoints/best_model.pt --run_classifier
```

## Dataset & Privacy Note

* Due to patient privacy and clinical data regulations, raw acoustic recordings and patient uroflowmetry records are not included in this repository. 
* *[Optional: Add instructions or links on how to request access to the dataset or format custom audio files for inference.]*

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@misc{kisitu_uroflow_2026,
  author       = {Kisitu, Wilfred and [Co-authors if applicable]},
  title        = {Development of a Machine Learning Model for Prediction of Acoustic Uroflowmetry},
  year         = {2026},
  howpublished \(= {\url{https://github.com/wilfredKisitu/Uroflow-prediction-algorithms}} \)}
```
