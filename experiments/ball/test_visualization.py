#!/usr/bin/env python3

import sys
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test')
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball')

import numpy as np
import matplotlib.pyplot as plt
from data_gen import BlockOffset

def test_single_images():
    """Generate and display single images for each class"""
    
    # Create model with different numbers of balls to test
    model = BlockOffset(n_balls=3)
    
    # Test each class (A-H = labels 0-7)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for i, label in enumerate(range(8)):  # Classes 0-7 (A-H)
        print(f"\nGenerating image for Class {chr(65+i)} (label={label})")
        
        # Generate single image
        image, y, z = model.single_image_gen(label)
        
        # Display
        axes[i].imshow(image)
        axes[i].set_title(f'Class {chr(65+i)} (label={label})')
        axes[i].axis('off')
        
        print(f"  Image shape: {image.shape}")
        print(f"  Ball positions (flattened): {z}")
    
    plt.tight_layout()
    plt.savefig('class_examples.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\nImages saved as 'class_examples.png'")

def test_intervention_effects():
    """Show how interventions affect ball positions"""
    
    model = BlockOffset(n_balls=5)  # Use more balls to see effects
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Test specific classes to see intervention effects
    test_labels = [0, 1, 2, 3]  # Control, A, B, C
    class_names = ['Control', 'Class A', 'Class B', 'Class C']
    
    for i, label in enumerate(test_labels):
        image, y, z = model.single_image_gen(label)
        
        axes[i].imshow(image)
        axes[i].set_title(f'{class_names[i]}\n(Ball pos: {z[:6]})')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('intervention_effects.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Intervention effects saved as 'intervention_effects.png'")

if __name__ == "__main__":
    print("=== Testing Single Images ===")
    test_single_images()
    
    print("\n=== Testing Intervention Effects ===")
    test_intervention_effects()
