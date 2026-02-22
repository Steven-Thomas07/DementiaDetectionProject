import os
import torch
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from .dataset import OASISDataset

def get_data_loaders(root_dir, batch_size=32, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Create train, validation, and test data loaders with the specified split ratios.

    Args:
        root_dir (str): Path to the root directory containing class folders.
        batch_size (int): Batch size for the data loaders.
        train_ratio (float): Proportion of data for training.
        val_ratio (float): Proportion of data for validation.
        test_ratio (float): Proportion of data for testing.

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Create the full dataset
    full_dataset = OASISDataset(root_dir, train=True)

    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size

    # Split the dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    # Update transforms for val and test (no augmentation)
    val_dataset.dataset.transform = OASISDataset(root_dir, train=False).transform
    test_dataset.dataset.transform = OASISDataset(root_dir, train=False).transform

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

def plot_sample_images(dataset, num_images=8):
    """
    Plot a sample of images from the dataset with their labels.

    Args:
        dataset: The dataset object.
        num_images (int): Number of images to plot.
    """
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.flatten()

    # Get random indices
    indices = np.random.choice(len(dataset), num_images, replace=False)

    class_names = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'Demented']

    for i, idx in enumerate(indices):
        image, label = dataset[idx]

        # Convert tensor to numpy and denormalize
        image = image.numpy().transpose((1, 2, 0))
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)

        axes[i].imshow(image)
        axes[i].set_title(f'Label: {class_names[label]}')
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()
