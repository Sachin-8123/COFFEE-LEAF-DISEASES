#!/usr/bin/env python3
"""
Display the class indices mapping for the coffee leaf disease dataset.
Shows how classes are mapped to numeric indices (without TensorFlow).
"""

import os
from pathlib import Path
from collections import OrderedDict

def get_class_indices(directory):
    """Get class indices from directory structure."""
    classes = sorted(os.listdir(directory))
    classes = [c for c in classes if os.path.isdir(os.path.join(directory, c))]
    class_indices = {cls: idx for idx, cls in enumerate(classes)}
    return class_indices, classes

# Get class indices from train directory
train_path = 'datasets/train'
train_indices, train_classes = get_class_indices(train_path)

# Get class indices from test directory
test_path = 'datasets/test'
test_indices, test_classes = get_class_indices(test_path)

print("\n" + "="*80)
print("CLASS INDICES MAPPING - TRAINING GENERATOR")
print("="*80)
print("\nTrain Generator Class Indices (Dictionary):")
print(train_indices)

print("\n" + "-"*80)
print("Formatted Class Mapping (Train):")
print("-"*80)
print(f"{'Class Name':<35} {'Index':<10}")
print("-"*80)

for class_name, idx in train_indices.items():
    print(f"{class_name:<35} {idx:<10}")

print("\n" + "="*80)
print("CLASS INDICES MAPPING - TEST GENERATOR")
print("="*80)
print("\nTest Generator Class Indices (Dictionary):")
print(test_indices)

print("\n" + "-"*80)
print("Formatted Class Mapping (Test):")
print("-"*80)
print(f"{'Class Name':<35} {'Index':<10}")
print("-"*80)

for class_name, idx in test_indices.items():
    print(f"{class_name:<35} {idx:<10}")

# Count samples
def count_samples(directory):
    """Count total image samples."""
    total = 0
    for class_dir in os.listdir(directory):
        class_path = os.path.join(directory, class_dir)
        if os.path.isdir(class_path):
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total += len(images)
    return total

train_samples = count_samples(train_path)
test_samples = count_samples(test_path)

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"\nTotal Classes: {len(train_indices)}")
print(f"Training Samples: {train_samples}")
print(f"Test Samples: {test_samples}")
print(f"Total Samples: {train_samples + test_samples}")
print("\n" + "="*80 + "\n")
