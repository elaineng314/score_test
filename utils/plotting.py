import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import random
import torch
import numpy as np
import zarr
import matplotlib.pyplot as plt

DEFAULT_CHANNELS = (1, 2, 3, 4, 5, 6)
RGB_MAP = {
    1: {
        'rgb': np.array([19, 0, 249]),
        'range': [0, 51]
    },
    2: {
        'rgb': np.array([42, 255, 31]),
        'range': [0, 107]
    },
    3: {
        'rgb': np.array([255, 0, 25]),
        'range': [0, 64]
    },
    4: {
        'rgb': np.array([45, 255, 252]),
        'range': [0, 191]
    },
    5: {
        'rgb': np.array([250, 0, 253]),
        'range': [0, 89]
    },
    6: {
        'rgb': np.array([254, 255, 40]),
        'range': [0, 191]
    }
}

DEFAULT_CHANNEL_RANGES_GENERATED = {
    1: (3, 30), 
    2: (15, 40), 
    3: (5, 11), 
    4: (7, 26), 
    5: (2, 8), 
    6: (12, 49)
}

def plot_channels(crop, title=None):
    """
    Plot all channels of a crop of tensor shape (1, C, H, W)
    Parameters
    ----------
    crop : input crop tensor (1, C, H, W)
    title: string specifying main title plot

    Returns
    -------
    None
    """
    _, axes = plt.subplots(2,3)
    for i, ax in enumerate(axes.flatten()):
        ax.axis('off')
        ax.imshow(crop[0, i, :, :].detach().cpu().float())
    plt.suptitle(title)
    plt.show()

def normalize_channel(channel, target_min, target_max):
    """
    Normalize a single channel to the range [target_min, target_max]
    Parameters
    ----------
    channel : np.ndarray
        Channel to normalize
    target_min : float
        Minimum value of the target range
    target_max : float
        Maximum value of the target range

    Returns
    -------
    np.ndarray
        Normalized channel
    """
    min_val = channel.min()
    max_val = channel.max()
    normalized = (channel - min_val) / (max_val - min_val) * (target_max - target_min) + target_min
    return normalized


def get_channel_ranges(actual_images):
    """
    Calculate the min and max values for each channel in the actual images
    Parameters
    ----------
    actual_images : np.ndarray
        Actual images to calculate channel ranges for
    
    Returns
    -------
    dict
        Dictionary containing the min and max values for each channel
    """
    channel_ranges = {}
    for i in range(actual_images.shape[-1]):
        channel_min = actual_images[:, :, i].min()
        channel_max = actual_images[:, :, i].max()
        channel_ranges[i + 1] = (channel_min, channel_max)  # Assuming channels are 1-indexed
    return channel_ranges


def normalize_generated_images(generated_images, channel_ranges=DEFAULT_CHANNEL_RANGES_GENERATED):
    """
    Normalize the generated images using the channel-specific ranges from actual images
    Parameters
    ----------
    generated_images : np.ndarray
        Generated images to normalize
    channel_ranges : dict
        Dictionary containing the min and max values for each channel

    Returns
    -------
    np.ndarray
        Normalized generated images
    """

    normalized_images = np.zeros_like(generated_images, dtype=float)
    for i in range(generated_images.shape[-1]):
        target_min, target_max = channel_ranges[i + 1]
        normalized_images[:, :, i] = normalize_channel(generated_images[:, :, i], target_min, target_max)
    return normalized_images

def convert_tensor_to_rgb(t, channels=DEFAULT_CHANNELS, rgb_map=RGB_MAP):
    """
    Converts and returns the image data as RGB image 
    (Inspired from https://github.com/recursionpharma/rxrx1-utils/blob/trunk/rxrx/io.py)

    Parameters
    ----------
    t : np.ndarray
        original image data
    channels : list of int
        channels to include
    rgb_map : dict
        the color mapping for each channel
        See rxrx.io.RGB_MAP to see what the defaults are.

    Returns
    -------
    np.ndarray the image data of the site as RGB channels
    """
    # Initialize an empty array for the RGB image
    im = np.zeros((32, 32, 3), dtype=float)
    
    for i, channel in enumerate(channels):
        # Normalize the channel values to [0, 1]
        x = (t[:, :, i] - rgb_map[channel]['range'][0]) / \
            (rgb_map[channel]['range'][1] - rgb_map[channel]['range'][0])
        x = np.clip(x, 0, 1)
        
        # Scale the normalized values by the RGB map
        for j in range(3):
            im[:, :, j] += x * rgb_map[channel]['rgb'][j]
    
    # Normalize the final RGB image to ensure values are within [0, 255]
    for j in range(3):
        max_val = np.max(im[:, :, j])
        if max_val > 0:
            im[:, :, j] = im[:, :, j] / max_val * 255
    
    # Clip values to the range [0, 255]
    im = np.clip(im, 0, 255).astype(int)
    
    return im

def plot_generated_images(labels, metadata, sampled_imgs):
    """
    Generates a grid of images based on the given labels, metadata, and sampled images.

    Args:
    - labels (Tensor): Tensor containing the labels of the images.
    - metadata (DataFrame): DataFrame containing the metadata with 'label' and 'sc_path' columns.
    - sampled_imgs (Tensor): Tensor containing the sampled images.

    Returns:
    - None

    Example usage:
    generate_images(labels, metadata, sampled_imgs)

    """
    num_images = len(labels)
    fig, axes = plt.subplots(4, 5, figsize=(25, 20))
    
    for i in range(4):
        for j in range(5):
            index = i * 5 + j  # Adjusted to ensure 5 images per row
            if index < num_images:
                l = labels[index].item()
                actual_path = metadata[metadata['label'] == l]['sc_path'].iloc[0]
                actual_img = torch.tensor(np.array(zarr.open(actual_path)))[random.randint(0, 20)]
                channel_ranges = get_channel_ranges(actual_img.detach().permute(1, 2, 0).cpu().numpy())
                normalized_img = normalize_generated_images(sampled_imgs[index].detach().permute(1, 2, 0).cpu().numpy(), channel_ranges)
                rgb_image = convert_tensor_to_rgb(normalized_img)

                ax = axes[i, j]
                ax.imshow(rgb_image)
                ax.axis('off')  # Hide the axes
                ax.set_title(f"Label {l}")

    plt.tight_layout()
    plt.show()


def plot_actual_images(labels, metadata):
    """
    Generates a grid of actual images based on the given labels and metadata.

    Args:
    - labels (Tensor): Tensor containing the labels of the images.
    - metadata (DataFrame): DataFrame containing the metadata with 'label' and 'sc_path' columns.

    Returns:
    - None
    """
    num_images = len(labels)
    fig, axes = plt.subplots(4, 5, figsize=(25, 20))
    
    for i in range(4):
        for j in range(5):
            index = i * 5 + j  # Adjusted to ensure 5 images per row
            if index < num_images:
                l = labels[index].item()
                actual_path = metadata[metadata['label'] == l]['sc_path'].iloc[random.randint(0, 2)]
                actual_img = torch.tensor(np.array(zarr.open(actual_path)))[random.randint(0, 5)]
                rgb_image = convert_tensor_to_rgb(actual_img.detach().permute(1, 2, 0).cpu().numpy())

                ax = axes[i, j]
                ax.imshow(rgb_image)
                ax.axis('off')  # Hide the axes
                ax.set_title(f"Label {l}")

    plt.tight_layout()
    plt.show()