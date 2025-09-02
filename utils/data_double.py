#%%
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import zarr
import numpy as np



def flatten_collate_fn(batch, batch_size=32):
    """"
    Flatten the pixels and labels from a batch of samples.
    Parameters
    ----------
    batch : list
        List of samples.
    batch_size : int
        Size of the sub batches.

    Returns
    -------
    pixels_tensor : torch.Tensor
        Tensor with the pixels of the images.
    labels_tensor : torch.Tensor
        Tensor with the labels of the images.
    """

    # flatten
    pixels = []
    labels_1 = []
    labels_2 = []

    for sample in batch:
        p, l1, l2 = sample
        if p is not None:
            pixels.append(p)
            labels_1.append(l1)
            labels_2.append(l2)

    pixels_tensor = torch.cat(pixels)
    labels_tensor_1 = torch.cat(labels_1)
    labels_tensor_2 = torch.cat(labels_2)

    # shuffle the tensors in the whole batch
    indices = torch.randperm(pixels_tensor.size(0))
    pixels_tensor = pixels_tensor[indices]
    labels_tensor_1 = labels_tensor_1[indices]
    labels_tensor_2 = labels_tensor_2[indices]

    # split
    pixels_tensor = torch.split(pixels_tensor, batch_size)
    labels_tensor_1 = torch.split(labels_tensor_1, batch_size)
    labels_tensor_2 = torch.split(labels_tensor_2, batch_size)

    # the splitting into sub batches below causes an error if the number of samples in the 
    # last tensor is equal to one. so we just remove the last sub batch if it has only one sample
    if len(pixels_tensor[-1]) == 1:
        pixels_tensor = pixels_tensor[:-1]
        labels_tensor_1 = labels_tensor_1[:-1]
        labels_tensor_2 = labels_tensor_2[:-1]

    return pixels_tensor, labels_tensor_1, labels_tensor_2

class CellImageDataSet(Dataset):
    """"
    Provides the pixels, corresponding label number for perturbation 1 and 2, and metadata for each row in metadata
    Parameters
    ----------
    metadata : pd.DataFrame
        Metadata with the paths to the images and the labels 1 and labels 2
    Returns
    -------
    pixels : torch.Tensor
        Tensor with the pixels of the images (n, 6, 32, 32)
    labels_1 : torch.Tensor
        Tensor with the labels of the images (n)
    labels_2 : torch.Tensor
        Tensor with the labels of the images (n)
    row_dict : dict
        Dictionary with the metadata of the single cells of the corresponding row
    Example
    -------
    metadata = pd.read_parquet(METADATA_PATH)
    dataset = CellImageDataSet(metadata)
    len(dataset) # should give length of metadata
    """

    def __init__(
        self, 
        metadata: pd.DataFrame
    ) -> None:
        self.metadata = metadata

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        pixels = torch.tensor(np.array(zarr.open(row['sc_path'], mode='r')), dtype=torch.float32)
        labels_1 = torch.tensor([row['label_1']]).repeat(pixels.shape[0])
        labels_2 = torch.tensor([row['label_2']]).repeat(pixels.shape[0])
        row_dict = [row.to_dict()] * pixels.shape[0]
        return pixels, labels_1, labels_2, row_dict

#%%
def gather_collate_fn(batch, include_row_dict=False, batch_size=256):
    """
    Gather the pixels and labels from a batch of samples.
    Parameters
    ----------
    batch : list
        List of samples.
    include_row_dict : bool
        Whether to include the dictionary the metadata of the images.
    batch_size : int
    
    Returns
    -------
    pixels_tensor : torch.Tensor
        Tensor with the pixels of the images.
    labels_tensor : torch.Tensor
        Tensor with the labels of the images.
    row_dicts : list
        List of dictionaries with the metadata of the images.
    """
    pixels = []
    labels_1 = []
    labels_2 = []
    row_dicts = []
    
    for sample in batch:
        p, l1, l2, row_dict = sample
        if p.shape[0] > 0:  # Ensure that sample is not empty
            pixels.append(p)
            labels_1.append(l1)
            labels_2.append(l2)
            row_dicts.append(row_dict)

    if len(pixels) == 0:
        return None

    
    row_dicts = [item for sublist in row_dicts for item in sublist]
    pixels_tensor = torch.cat(pixels)
    labels_tensor_1 = torch.cat(labels_1)
    labels_tensor_2 = torch.cat(labels_2)
    
    if include_row_dict:
        
        if batch_size >= pixels_tensor.shape[0]:
            return pixels_tensor, labels_tensor_1, labels_tensor_2, row_dicts
        else:
            idx = np.random.choice(pixels_tensor.shape[0], size=batch_size, replace=False)
            return pixels_tensor[idx], labels_tensor_1[idx], labels_tensor_2[idx], [row_dicts[i] for i in idx]
    else:
        if batch_size >= pixels_tensor.shape[0]:
            return pixels_tensor, labels_tensor_1, labels_tensor_2
        else:
            idx = np.random.choice(pixels_tensor.shape[0], size=batch_size, replace=False)
            return pixels_tensor[idx], labels_tensor_1[idx], labels_tensor_2[idx]


