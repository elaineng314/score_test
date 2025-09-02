#!/usr/bin/env python3

import sys
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test')
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball')

import numpy as np
import matplotlib.pyplot as plt
import os

def visualize_generated_dataset():
    """Load and visualize the generated dataset"""
    
    obs_dir = "experiments/ball/data/obs"
    latent_dir = "experiments/ball/data/latent"
    
    # Check if data exists
    obs_file = os.path.join(obs_dir, "dat_all.npy")
    label_file = os.path.join(obs_dir, "label_all.npy")
    latent_file = os.path.join(latent_dir, "dat_all.npy")
    
    if not os.path.exists(obs_file):
        print(f"Data not found at {obs_file}")
        print("Run data_gen.py first to generate the dataset!")
        return
    
    # Load data
    print("Loading generated dataset...")
    images = np.load(obs_file)
    labels = np.load(label_file)
    latents = np.load(latent_file)
    
    print(f"Dataset info:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Latents shape: {latents.shape}")
    print(f"  Unique labels: {np.unique(labels)}")
    print(f"  Samples per class: {len(labels) // len(np.unique(labels))}")
    
    # Show examples from each class
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for class_idx in range(8):
        # Get first image from each class
        class_mask = labels == class_idx
        if np.any(class_mask):
            first_idx = np.where(class_mask)[0][0]
            image = images[first_idx]
            latent = latents[first_idx]
            
            axes[class_idx].imshow(image)
            latent_str = ", ".join([f"{v:.2f}" for v in latent[:4]])
            axes[class_idx].set_title(f'Class {chr(65+class_idx)}\nLatent: {latent_str}...')
            axes[class_idx].axis('off')
        else:
            axes[class_idx].text(0.5, 0.5, f'No data\nfor class {class_idx}', 
                                ha='center', va='center', transform=axes[class_idx].transAxes)
            axes[class_idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_examples.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Dataset examples saved as 'dataset_examples.png'")

def compare_classes():
    """Compare multiple samples from different classes"""
    
    obs_file = "experiments/ball/data/obs/dat_all.npy"
    label_file = "experiments/ball/data/obs/label_all.npy"
    
    if not os.path.exists(obs_file):
        print("Generate data first using data_gen.py!")
        return
    
    images = np.load(obs_file)
    labels = np.load(label_file)
    
    # Show 3 examples each from classes 0, 1, 2, 3
    fig, axes = plt.subplots(4, 3, figsize=(12, 16))
    
    for class_idx in range(4):
        class_mask = labels == class_idx
        class_images = images[class_mask]
        
        for sample_idx in range(3):
            if sample_idx < len(class_images):
                axes[class_idx, sample_idx].imshow(class_images[sample_idx])
                axes[class_idx, sample_idx].set_title(f'Class {chr(65+class_idx)} - Sample {sample_idx+1}')
            else:
                axes[class_idx, sample_idx].text(0.5, 0.5, 'No data', 
                                                ha='center', va='center', transform=axes[class_idx, sample_idx].transAxes)
            axes[class_idx, sample_idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('class_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Class comparison saved as 'class_comparison.png'")

if __name__ == "__main__":
    print("=== Visualizing Generated Dataset ===")
    visualize_generated_dataset()
    
    print("\n=== Comparing Classes ===")
    compare_classes()
