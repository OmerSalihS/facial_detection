# Face Recognition using PCA
## CSE 402 Biometrics and Pattern Recognition - Homework 3

**Name(s):** [Your Name(s)]  
**Date:** [Submission Date]

---

## Answers to Questions

### Q0: Data Splitting
**Answer:** Split data into training and testing sets. For each subject, images labeled 'centerlight' are used for testing, and all other images are used for training.

**Result:** 
- Training images: 150
- Testing images: 15

### Q1: Data Matrix Construction
**Answer:** Load all training images and represent them as a matrix X.

**Result:** 
- Matrix X dimensions: **5412 × 150**
- D = 5412 (number of pixels: 66 × 82)
- N = 150 (number of training images)

### Q2: Mean Face
**Answer:** Compute the mean image vector μ and visualize the mean face.

**Result:** 
- Mean face vector shape: (5412, 1)
- Visualization:

![Mean Face](images/mean_face.png)

### Q3: Data Centering
**Answer:** Subtract the mean image vector from all image vectors.

**Result:** 
- Centered data matrix shape: 5412 × 150
- All images are now centered around zero

### Q4: Covariance Matrix
**Answer:** Compute the covariance matrix C.

**Result:** 
- Covariance matrix C dimensions: **5412 × 5412**
- Formula: C = (1/N) × X_centered × X_centered^T

### Q5: Eigen Decomposition
**Answer:** Compute eigenvalues and eigenvectors of the covariance matrix C.

**Result:** 
- Number of eigenvalues: 5412
- Largest eigenvalue: 2,588,831.86
- Smallest eigenvalue: ~0.00
- Each column of eigenvector matrix V is an eigenvector (eigenface)

### Q6: Principal Components for 95% Variance
**Answer:** Calculate how many principal components are needed to represent 95% of the total variance.

**Result:** 
- **k = 37** principal components
- Actual variance captured: **95.08%**

### Q7: Eigenface Visualization
**Answer:** Visualize the top 2 principal components (eigenfaces) with the largest eigenvalues.

**Result:** 

**Eigenface 1 (Largest Eigenvalue):**
![Eigenface 1](images/eigenface_1.png)

**Eigenface 2 (Second Largest Eigenvalue):**
![Eigenface 2](images/eigenface_2.png)

### Q8: Projection to PCA Subspace
**Answer:** For all testing images, compute their coordinates in the k-dimensional subspace using w = V^T × (x - μ).

**Result:** 
- Training projections W shape: (37, 150)
- Testing projections W shape: (37, 15)
- V is the matrix of k=37 eigenvectors (5412 × 37)

### Q9: Classification and Accuracy
**Answer:** Use w as the representation of both training and testing images, and assign labels to testing images using nearest neighbor classification.

**Result:** 
- **Recognition Accuracy: 80.00%**
- Correct predictions: 12 out of 15 test images
- Classification method: Nearest neighbor in PCA subspace (Euclidean distance)

---

## Summary

- **Number of principal components (k):** 37
- **Variance captured:** 95.08%
- **Recognition accuracy:** 80.00%
