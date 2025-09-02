#%%
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import zarr
import numpy as np



def flatten_collate_fn(batch, batch_size=32):
    """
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
    labels = []

    for sample in batch:
        p, l = sample
        if p is not None:
            pixels.append(p)
            labels.append(l)

    pixels_tensor = torch.cat(pixels)
    labels_tensor = torch.cat(labels)

    # shuffle the tensors in the whole batch
    indices = torch.randperm(pixels_tensor.size(0))
    pixels_tensor = pixels_tensor[indices]
    labels_tensor = labels_tensor[indices]

    # split
    pixels_tensor = torch.split(pixels_tensor, batch_size)
    labels_tensor = torch.split(labels_tensor, batch_size)

    # the splitting into sub batches below causes an error if the number of samples in the 
    # last tensor is equal to one. so we just remove the last sub batch if it has only one sample
    if len(pixels_tensor[-1]) == 1:
        pixels_tensor = pixels_tensor[:-1]
        labels_tensor = labels_tensor[:-1]

    return pixels_tensor, labels_tensor

class CellImageDataSet(Dataset):
    """
    Parameters
    ----------
    metadata: pd.DataFrame
        DataFrame with the metadata of the images. It must contain at least the columns 'sc_path' and 'label'.
    include_row_dict: bool
        Whether to include the row dictionary in the output.

    Returns
    -------
    pixels: torch.Tensor
        Tensor with the pixels of the image.-
    labels: torch.Tensor
    

    Example 1 (Inference) : With row dictionary, flat batch
    ------------------------------
    metadata = pd.read_parquet(METADATA_PATH)
    ds = CellImageDataSet(metadata, include_row_dict=True)
    dl = DataLoader(ds, batch_size=4, collate_fn=gather_collate_fn)
    pixels, labels, row_dicts = next(iter(dl)) # pixels and labels are tensors with 4000 samples each

    Example 2 (Training): Without row dictionary, sub-batches 
    ---------------------------------
    metadata = pd.read_parquet(METADATA_PATH)
    ds = CellImageDataSet(metadata)
    dl = DataLoader(ds, batch_size=10, collate_fn=lambda x: flatten_collate_fn(x, batch_size=256))
    pixels, labels = next(iter(dl))
    p, l = next(iter(zip(pixels, labels))) # p and l are tensors with 256 samples each
    """
    def __init__(
        self, 
        metadata: pd.DataFrame,
        include_row_dict: bool = False
    ) -> None:
        self.metadata = metadata
        self.include_row_dict = include_row_dict

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        if self.include_row_dict:
            pixels = torch.tensor(np.array(zarr.open(row['sc_path'])), dtype=torch.float32)
            labels = torch.tensor([row['label']]).repeat(pixels.shape[0])
            row_dict = row.to_dict()
            return pixels, labels, row_dict
        else:
            try:
                pixels = torch.tensor(np.array(zarr.open(row['sc_path'])), dtype=torch.float32)
                labels = torch.tensor([row['label']]).repeat(pixels.shape[0])
            except Exception as e:
                print(f"Error loading {row['sc_path']}")
                print(e)
                return None
            return pixels, labels

class CellEmbeddingDataSet(Dataset):
    """
    Parameters
    ----------
    metadata: pd.DataFrame
        DataFrame with the metadata of the images. It must contain at least the columns 'sc_path' and 'label'.
    include_row_dict: bool
        Whether to include the row dictionary in the output.

    Returns
    -------
    pixels: torch.Tensor
        Tensor with the pixels of the image.-
    labels: torch.Tensor
    

    Example 1 (Inference) : With row dictionary, flat batch
    ------------------------------
    metadata = pd.read_parquet(METADATA_PATH)
    ds = CellImageDataSet(metadata, include_row_dict=True)
    dl = DataLoader(ds, batch_size=4, collate_fn=gather_collate_fn)
    pixels, labels, row_dicts = next(iter(dl)) # pixels and labels are tensors with 4000 samples each

    Example 2 (Training): Without row dictionary, sub-batches 
    ---------------------------------
    metadata = pd.read_parquet(METADATA_PATH)
    ds = CellImageDataSet(metadata)
    dl = DataLoader(ds, batch_size=10, collate_fn=lambda x: flatten_collate_fn(x, batch_size=256))
    pixels, labels = next(iter(dl))
    p, l = next(iter(zip(pixels, labels))) # p and l are tensors with 256 samples each
    """
    def __init__(
        self, 
        metadata: pd.DataFrame,
        include_row_dict: bool = False
    ) -> None:
        self.metadata = metadata
        self.include_row_dict = include_row_dict

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        file_path = row['sc_path'].replace('crops', 'embeddings')
        if self.include_row_dict:
            emb = torch.tensor(np.array(zarr.open(file_path)), dtype=torch.float32)
            labels = torch.tensor([row['label']]).repeat(emb.shape[0])
            row_dict = row.to_dict()
            return emb, labels, row_dict
        else:
            try:
                emb = torch.tensor(np.array(zarr.open(file_path)), dtype=torch.float32)
                labels = torch.tensor([row['label']]).repeat(emb.shape[0])
            except Exception as e:
                print(f"Error loading {file_path}")
                print(e)
                return None
            return emb, labels
    
#%%
def gather_collate_fn(batch):
    """
    Gather the pixels and labels from a batch of samples.
    Parameters
    ----------
    batch : list
        List of samples.
    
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
    labels = []
    row_dicts = []
    for sample in batch:
        p, l, row_dict = sample
        pixels.append(p)
        labels.append(l)
        row_dict['n'] = p.shape[0]
        row_dicts.append(row_dict)
    pixels_tensor = torch.cat(pixels)
    labels_tensor = torch.cat(labels)
    return pixels_tensor, labels_tensor, row_dicts


# #%%
# class CellImageDataSet(Dataset):
#     """
#     Parameters
#     ----------
#     metadata: pd.DataFrame
#         DataFrame with the metadata of the images. It must contain at least the columns 'sc_path' and 'label'.
#     include_row_dict: bool
#         Whether to include the row dictionary in the output.

#     Returns
#     -------
#     pixels: torch.Tensor
#         Tensor with the pixels of the image.-
#     labels: torch.Tensor
    

#     Example 1 (Inference) : With row dictionary, flat batch
#     ------------------------------
#     metadata = pd.read_parquet(METADATA_PATH)
#     ds = CellImageDataSet(metadata, include_row_dict=True)
#     dl = DataLoader(ds, batch_size=4, collate_fn=gather_collate_fn)
#     pixels, labels, row_dicts = next(iter(dl)) # pixels and labels are tensors with 4000 samples each

#     Example 2 (Training): Without row dictionary, sub-batches 
#     ---------------------------------
#     metadata = pd.read_parquet(METADATA_PATH)
#     ds = CellImageDataSet(metadata)
#     dl = DataLoader(ds, batch_size=10, collate_fn=lambda x: flatten_collate_fn(x, batch_size=256))
#     pixels, labels = next(iter(dl))
#     p, l = next(iter(zip(pixels, labels))) # p and l are tensors with 256 samples each
#     """
#     def __init__(
#         self, 
#         metadata: pd.DataFrame,
#         include_row_dict: bool = False,
#         include_cols: list = []
#     ) -> None:
#         self.metadata = metadata
#         self.include_row_dict = include_row_dict
#         self.include_cols = ['rec_id_x']

#     def __len__(self):
#         return len(self.metadata)

#     def __getitem__(self, idx):
#         row = self.metadata.iloc[idx]
#         if self.include_row_dict:
#             pixels = torch.tensor(np.array(zarr.open(row['sc_path'])), dtype=torch.float32)
#             labels = torch.tensor([row['label']]).repeat(pixels.shape[0])
#             row_dict = row.to_dict()
#             return pixels, labels, row_dict
#         else:
#             pixels = torch.tensor(np.array(zarr.open(row['sc_path'])), dtype=torch.float32)
#             labels = torch.tensor([row['label']]).repeat(pixels.shape[0])
#             return pixels, labels
    
#     def __getitem__(self, idx):
#         row = self.metadata.iloc[idx]
#         if self.include_row_dict:
#             row_dict = row.to_dict()
#             include_cols = ['rec_id_x']

#             pixels = torch.tensor(np.array(zarr.open(row['sc_path'])), dtype=torch.float32)
#             labels = torch.tensor([row['label']]).repeat(pixels.shape[0])
#             num_cells = pixels.shape[0]

#             idx_dict = {col: idx for idx, col in enumerate(include_cols)}
#             for col in include_cols:
#                 val = row[col]
#                 val = [val] * num_cells
#                 idx_dict[col] = val    
#             return pixels, labels, idx_dict
#         else:
#             pixels = torch.tensor(np.array(zarr.open(row['sc_path'])), dtype=torch.float32)
#             labels = torch.tensor([row['label']]).repeat(pixels.shape[0])
#             return pixels, labels

# # %%
# METADATA_PATH = '/mnt/ps/home/CORP/jana.osea/project/score-estimators/data/unit_test/metadata_unit_test_phenoprint.pq'
# LABEL_PATH = '//mnt/ps/home/CORP/jana.osea/project/score-estimators/data/unit_test/label_dict_phenoprint.pkl'
# # %%
# metadata = pd.read_parquet(METADATA_PATH)
# ds = CellImageDataSet(metadata, include_row_dict=True)
# dl = DataLoader(ds, batch_size=4, collate_fn=gather_collate_fn)
# # %%
# pixels, labels, dicts = next(iter(dl))

# #%%
# dicts[0]

# #%%
# metadata

# # %%
# pixels.shape

# # %%
# idx = 2
# row = metadata.iloc[idx]
# row_dict = row.to_dict()
# include_cols = ['rec_id_x']

# pixels = torch.tensor(np.array(zarr.open(row['sc_path'])), dtype=torch.float32)
# labels = torch.tensor([row['label']]).repeat(pixels.shape[0])
# num_cells = pixels.shape[0]

# idx_dict = {col: idx for idx, col in enumerate(include_cols)}
# for col in include_cols:
#     val = row[col]
#     val = [val] * num_cells
#     idx_dict[col] = val

# #%%
# idx_dict

# # %%
