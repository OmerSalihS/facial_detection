"""
Face Recognition using Principal Component Analysis (PCA)
CSE 402 Biometrics and Pattern Recognition - Homework 3

This script implements PCA-based face recognition following the homework requirements.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import os
from glob import glob
from pgm_reader import Reader


def split_train_test(data_dir='../data'):
    """
    Q0: Split data into training and testing sets.
    For each subject, 'centerlight' images are testing, rest are training.
    
    Returns:
        train_files: List of training image file paths
        test_files: List of testing image file paths
        train_labels: List of subject labels for training images
        test_labels: List of subject labels for testing images
    """
    train_files = []
    test_files = []
    train_labels = []
    test_labels = []
    
    # Get all PGM files
    all_files = sorted(glob(os.path.join(data_dir, '*.pgm')))
    
    for filepath in all_files:
        filename = os.path.basename(filepath)
        # Extract subject number (e.g., 'subject01' -> 1)
        subject_num = int(filename.split('.')[0].replace('subject', ''))
        
        if 'centerlight' in filename:
            test_files.append(filepath)
            test_labels.append(subject_num)
        else:
            train_files.append(filepath)
            train_labels.append(subject_num)
    
    print(f"Q0: Split complete - {len(train_files)} training images, {len(test_files)} testing images")
    return train_files, test_files, train_labels, test_labels


def load_images(file_list, reader):
    """
    Load images from file list and return as flattened vectors.
    
    Args:
        file_list: List of image file paths
        reader: PGM Reader instance
        
    Returns:
        Matrix where each column is a flattened image vector
    """
    images = []
    for filepath in file_list:
        img = reader.read_pgm(filepath)
        # Flatten image to 1D vector
        img_vector = img.flatten()
        images.append(img_vector)
    
    # Stack as columns: D x N matrix
    X = np.column_stack(images)
    return X


def compute_mean_face(X):
    """
    Q2: Compute the mean image vector.
    
    Args:
        X: Data matrix (D x N)
        
    Returns:
        Mean face vector (D x 1)
    """
    mu = np.mean(X, axis=1, keepdims=True)
    return mu


def visualize_face(face_vector, height, width, title="Face", save_path=None):
    """
    Visualize a face vector as an image.
    
    Args:
        face_vector: Flattened face vector (D x 1 or 1D array)
        height: Image height
        width: Image width
        title: Plot title
        save_path: Optional path to save the figure
    """
    face_image = face_vector.reshape(height, width)
    plt.figure(figsize=(6, 8))
    plt.imshow(face_image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    Saved: {save_path}")
    else:
        # Generate filename from title
        filename = title.lower().replace(' ', '_').replace('(', '').replace(')', '').replace(',', '') + '.png'
        save_path = filename
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"    Saved: {save_path}")
    
    plt.close()  # Close figure to free memory


def subtract_mean(X, mu):
    """
    Q3: Subtract mean from all image vectors.
    
    Args:
        X: Data matrix (D x N)
        mu: Mean vector (D x 1)
        
    Returns:
        Centered data matrix (D x N)
    """
    X_centered = X - mu
    return X_centered


def compute_covariance(X_centered):
    """
    Q4: Compute the covariance matrix.
    
    Args:
        X_centered: Centered data matrix (D x N)
        
    Returns:
        Covariance matrix (D x D)
    """
    # C = (1/N) * X_centered * X_centered^T
    N = X_centered.shape[1]
    C = (1.0 / N) * np.dot(X_centered, X_centered.T)
    return C


def compute_eigen(C):
    """
    Q5: Compute eigenvalues and eigenvectors of covariance matrix.
    
    Args:
        C: Covariance matrix (D x D)
        
    Returns:
        eigenvalues: Array of eigenvalues (sorted descending)
        eigenvectors: Matrix of eigenvectors (each column is an eigenvector)
    """
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    
    # Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    return eigenvalues, eigenvectors


def find_num_components(eigenvalues, variance_threshold=0.95):
    """
    Q6: Find number of principal components needed for given variance threshold.
    
    Args:
        eigenvalues: Array of eigenvalues
        variance_threshold: Desired variance threshold (default 0.95 for 95%)
        
    Returns:
        k: Number of components needed
    """
    total_variance = np.sum(eigenvalues)
    cumulative_variance = np.cumsum(eigenvalues) / total_variance
    
    k = np.where(cumulative_variance >= variance_threshold)[0][0] + 1
    
    print(f"Q6: Number of components for {variance_threshold*100}% variance: {k}")
    print(f"    Actual variance captured: {cumulative_variance[k-1]*100:.2f}%")
    
    return k


def project_to_subspace(X, V, mu):
    """
    Q8: Project images to PCA subspace.
    
    Args:
        X: Data matrix (D x N) - can be training or testing
        V: Eigenvector matrix (D x k)
        mu: Mean vector (D x 1)
        
    Returns:
        W: Projected coordinates (k x N)
    """
    # W = V^T * (X - mu)
    X_centered = X - mu
    W = np.dot(V.T, X_centered)
    return W


def classify_test_images(W_train, W_test, train_labels, test_labels):
    """
    Q9: Classify testing images using nearest neighbor in PCA subspace.
    
    Args:
        W_train: Training projections (k x N_train)
        W_test: Testing projections (k x N_test)
        train_labels: Training labels
        test_labels: True testing labels
        
    Returns:
        predictions: Predicted labels for test images
        accuracy: Recognition accuracy
    """
    predictions = []
    
    # For each test image, find nearest training image
    for i in range(W_test.shape[1]):
        test_proj = W_test[:, i:i+1]  # k x 1
        
        # Compute Euclidean distances to all training images
        distances = np.linalg.norm(W_train - test_proj, axis=0)
        
        # Find nearest neighbor
        nearest_idx = np.argmin(distances)
        predicted_label = train_labels[nearest_idx]
        predictions.append(predicted_label)
    
    # Compute accuracy
    predictions = np.array(predictions)
    test_labels = np.array(test_labels)
    correct = np.sum(predictions == test_labels)
    accuracy = correct / len(test_labels) * 100
    
    print(f"\nQ9: Recognition Results:")
    print(f"    Correct predictions: {correct}/{len(test_labels)}")
    print(f"    Recognition accuracy: {accuracy:.2f}%")
    
    return predictions, accuracy


def main():
    """Main function to run all homework questions."""
    
    print("=" * 60)
    print("Face Recognition using PCA")
    print("=" * 60)
    
    # Initialize reader
    reader = Reader()
    
    # Q0: Split data
    train_files, test_files, train_labels, test_labels = split_train_test()
    
    # Q1: Load training images
    print("\nQ1: Loading training images...")
    X_train = load_images(train_files, reader)
    D, N = X_train.shape
    print(f"    Data matrix X shape: {D} x {N} (D={D} pixels, N={N} images)")
    
    # Get image dimensions for visualization
    sample_img = reader.read_pgm(train_files[0])
    img_height, img_width = sample_img.shape
    
    # Q2: Compute mean face
    print("\nQ2: Computing mean face...")
    mu = compute_mean_face(X_train)
    print(f"    Mean face vector shape: {mu.shape}")
    visualize_face(mu, img_height, img_width, "Mean Face", "mean_face.png")
    
    # Q3: Subtract mean
    print("\nQ3: Subtracting mean from all images...")
    X_train_centered = subtract_mean(X_train, mu)
    print(f"    Centered data shape: {X_train_centered.shape}")
    
    # Q4: Compute covariance matrix
    print("\nQ4: Computing covariance matrix...")
    C = compute_covariance(X_train_centered)
    print(f"    Covariance matrix C shape: {C.shape}")
    
    # Q5: Compute eigenvalues and eigenvectors
    print("\nQ5: Computing eigenvalues and eigenvectors...")
    eigenvalues, eigenvectors = compute_eigen(C)
    print(f"    Number of eigenvalues: {len(eigenvalues)}")
    print(f"    Largest eigenvalue: {eigenvalues[0]:.2f}")
    print(f"    Smallest eigenvalue: {eigenvalues[-1]:.2f}")
    
    # Q6: Find number of components for 95% variance
    print("\nQ6: Finding number of components for 95% variance...")
    k = find_num_components(eigenvalues, variance_threshold=0.95)
    
    # Q7: Visualize top 2 eigenfaces
    print("\nQ7: Visualizing top 2 eigenfaces...")
    V_top2 = eigenvectors[:, :2]
    visualize_face(V_top2[:, 0], img_height, img_width, "Eigenface 1 (Largest Eigenvalue)", "eigenface_1.png")
    visualize_face(V_top2[:, 1], img_height, img_width, "Eigenface 2 (Second Largest Eigenvalue)", "eigenface_2.png")
    
    # Q8: Project to PCA subspace
    print("\nQ8: Projecting images to PCA subspace...")
    V_k = eigenvectors[:, :k]  # D x k
    W_train = project_to_subspace(X_train, V_k, mu)
    print(f"    Training projections W shape: {W_train.shape}")
    
    # Load and project testing images
    print("    Loading testing images...")
    X_test = load_images(test_files, reader)
    W_test = project_to_subspace(X_test, V_k, mu)
    print(f"    Testing projections W shape: {W_test.shape}")
    
    # Q9: Classify and compute accuracy
    print("\nQ9: Classifying test images...")
    predictions, accuracy = classify_test_images(W_train, W_test, train_labels, test_labels)
    
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  - Number of principal components (k): {k}")
    print(f"  - Recognition accuracy: {accuracy:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()

