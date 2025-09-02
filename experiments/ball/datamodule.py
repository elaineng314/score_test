from typing import Union

import numpy as np

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, random_split

# import sys
# from tqdm import tqdm
# import pandas as pd


class LabelMap:
    """
    Example:
    ----------------------------
    di = LabelMap([0,1 ,2 ,3])
    di.tb
    di.invtb
    di.get_flatten_idx({1, 2})
    di.get_unflatten_idx(5)
    """

    def __init__(self, single_perts_list):
        self.nsingle_perts = len(single_perts_list)
        self.all_double = [
            (single_perts_list[i], single_perts_list[j])
            for i in range(self.nsingle_perts)
            for j in range(i + 1, self.nsingle_perts)
        ]
        self.all_singles = [("control",)] + [(i,) for i in single_perts_list]
        self.nclass = 1 + self.nsingle_perts + len(self.all_double)
        self.all_class = self.all_singles + self.all_double
        self.labels = [i for i in range(self.nclass)]
        self.tb = {i: self.all_class[i] for i in range(self.nclass)}
        self.invtb = {v: k for k, v in self.tb.items()}

    def get_flatten_idx(self, c):
        return self.invtb[tuple(c)]

    def get_unflatten_idx(self, idx):
        return set(self.tb[idx])


#################################
# data module for pl
##################################
class Balldata(Dataset):
    """
    Dataset instantiation for training a neural ratio estimator
    """

    def __init__(
        self,
        data_dir="experiments/ball/data/dat_all.npy",
        label_dir="experiments/ball/data/label_all.npy",
        normalize=True, # if normalize, transform data to whole real line 
    ):
        self.data = torch.tensor(np.load(data_dir), dtype=torch.float32).swapaxes(
                1, 3
            )  # put channel dimension to the second
        if normalize:
            self.data = torch.logit(self.data/255, eps = 1e-6)

        self.labels = torch.LongTensor(np.load(label_dir))
        self.label_set = torch.unique(self.labels)
        self.labelmap = LabelMap([0, 1, 2, 3])

    def __len__(self):
        assert self.data.shape[0] == self.labels.shape[0]
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    # get control or perts data
    def get_control(self):
        print(f"extracting control group")
        return self.data[self.labels == 0]

    def get_perturb(self, perturbation: Union[int, tuple]):
        if isinstance(perturbation, tuple):
            c1 = self.labelmap.get_flatten_idx(perturbation)
        else:
            c1 = self.labelmap.get_flatten_idx((perturbation,))
        print(f"extracting data for label {c1}")
        return self.data[self.labels == c1]


# dat_obj = Balldata()
# dat_obj.get_perturb(1)
# Xp = dat_obj.get_perturb((1,2))
# Xc = dat_obj.get_control()


class Balldatamodule(pl.LightningDataModule):
    """
    DataModule instantiation for synthetic NRE training
    """
    def __init__(
        self,
        data_dir="experiments/ball/data/dat_all.npy",
        label_dir="experiments/ball/data/label_all.npy",
        batch_size: int = 128,
        num_workers: int = 16,
        train_val_test_split=(0.9, 0.1, 0),
        random_seed=123,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.dataset = Balldata(data_dir, label_dir, normalize=True)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_val_test_split = train_val_test_split
        self.random_seed = random_seed

    def setup(self, stage=None):
        train_size = int(self.train_val_test_split[0] * len(self.dataset))
        val_size = int(self.train_val_test_split[1] * len(self.dataset))
        test_size = len(self.dataset) - train_size - val_size
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            self.dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(self.random_seed),
        )

    def train_dataloader(self):
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )
