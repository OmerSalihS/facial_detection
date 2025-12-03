# Face Recognition using Principal Component Analysis (PCA)

Face recognition system implemented using Principal Component Analysis for CSE 402 Biometrics and Pattern Recognition.

## Overview

This project implements a complete PCA-based face recognition pipeline that:
- Processes 165 face images (150 training, 15 testing)
- Reduces dimensionality from 5,412 to 37 dimensions while maintaining 95% variance
- Achieves 80% recognition accuracy using nearest neighbor classification

## Features

- **Data Pipeline**: Automated train/test splitting, image loading, and preprocessing
- **PCA Implementation**: Complete eigenface computation and dimensionality reduction
- **Face Recognition**: Nearest neighbor classification in PCA subspace
- **Visualization**: Mean face and eigenface generation

## Results

- **Principal Components (k)**: 37 (captures 95.08% variance)
- **Recognition Accuracy**: 80.00% (12/15 correct)
- **Dimensionality Reduction**: 5,412 → 37 dimensions

## Project Structure

```
.
├── code/
│   ├── face_recognition_pca.py  # Main implementation (Q0-Q9)
│   └── pgm_reader.py            # PGM image file reader
├── data/                        # Face image dataset
└── submission/
    ├── code/                   # Submission code files
    ├── images/                  # Visualizations (mean face, eigenfaces)
    └── REPORT_TEMPLATE.md       # Report template

```

## Requirements

```bash
pip install numpy matplotlib
```

## Usage

```bash
cd code
python face_recognition_pca.py
```

The script will:
1. Split data into training/testing sets
2. Load and preprocess images
3. Compute PCA components
4. Generate visualizations
5. Classify test images and report accuracy

## Implementation Details

### Q0-Q9 Implementation
- **Q0**: Data splitting (centerlight → test, others → train)
- **Q1**: Data matrix construction (5412 × 150)
- **Q2**: Mean face computation and visualization
- **Q3**: Data centering
- **Q4**: Covariance matrix computation
- **Q5**: Eigenvalue/eigenvector decomposition
- **Q6**: Principal component selection (k=37 for 95% variance)
- **Q7**: Top 2 eigenface visualization
- **Q8**: Projection to PCA subspace: w = V^T × (x - μ)
- **Q9**: Nearest neighbor classification and accuracy computation

## Visualizations

The project generates:
- **Mean Face**: Average face across all training images
- **Eigenface 1**: First principal component (largest eigenvalue)
- **Eigenface 2**: Second principal component

## Author

Omer Salih Sipahioglu

## License

Educational project for CSE 402 Biometrics and Pattern Recognition

