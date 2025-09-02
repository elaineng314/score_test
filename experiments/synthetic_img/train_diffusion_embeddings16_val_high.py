#%%
import os
import copy
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch import optim
import torch.nn as nn
from tqdm import tqdm
import datetime
import pandas as pd
from torch.utils.data import DataLoader, Dataset
import wandb
import sys
from datetime import datetime

# Import custom modules
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test')
#from utils.modelling import Normalizer, count_parameters
#from utils.data_double import CellImageDataSet, gather_collate_fn

# Ball dataset
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test')
from experiments.ball.datamodule import Balldata, LabelMap
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm as tqdm

# Lightning
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint

# Diffusers
from diffusers import DDPMScheduler, UNet2DModel
from torch_ema import ExponentialMovingAverage as EMA

# Classifier
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from typing import Optional
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score
from datetime import datetime
from torchvision import transforms
from torchvision.models import resnet18

#%%
# Constants
NUM_EPOCHS = 100
BATCH_SIZE = 512
NUM_WORKERS = 8
NUM_NODES = 1

IMG_SIZE = 32
NUM_CHANNELS = 3
NUM_TRAIN_TIMESTEPS = 1000

NUM_CLASSES = 9 # (0-7: pert 0-7, 8: empty)
EMB_SIZE = 128
CKPT_EVERY_N_STEPS = 1000


DATA_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/dat_all.npy'
LABEL_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/label_all.npy'


EMB_DIM = 16
EMBEDDING_FILE = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/embeddings_val_high/embeddings_16.npy'


if len(sys.argv) > 2:
    EMB_DIM = int(sys.argv[1])
    EMBEDDING_FILE = sys.argv[2]

#%%
globals_copy = globals().copy()
for var_name, var_value in globals_copy.items():
    if var_name.isupper():
        print(f'{var_name}: {var_value}')

#%%
class Diffusion:
    def __init__(
        self, 
        noise_steps=500, 
        beta_start=1e-4,
        beta_end=0.02,
        ) -> None:

        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end

        self.beta = self.prepare_noise_schedule()
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def noise_data(self, x, t):
        device = x.device
        alpha_hat_device = self.alpha_hat.to(device)
        sqrt_alpha_hat = torch.sqrt(alpha_hat_device[t])[:, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat_device[t])[:, None]
        Ɛ = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * Ɛ, Ɛ

    def sample_timesteps(self, n):
        return torch.randint(low=1, high=self.noise_steps, size=(n,))

#%%
class TwoClassMLP(nn.Module):
    # loosely based on TAB-DDPM
    # https://github.com/yandex-research/tab-ddpm

    def __init__(
        self, 
        in_dim, 
        time_dim=128, 
        num_classes=9):
        super().__init__()
        self.time_dim = time_dim
        self.label_emb_1 = nn.Embedding(num_classes, time_dim)
        self.label_emb_2 = nn.Embedding(num_classes, time_dim)
        self.proj = nn.Linear(in_dim, time_dim)
        self.net = nn.Sequential(
            nn.Linear(time_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, in_dim)
        )

    def pos_encoding(self, t):
        position = t / 10000 ** (2 * (torch.arange(self.time_dim, device=t.device).float() // 2) / self.time_dim)
        pe_sin = torch.sin(position[:, 0::2])
        pe_cos = torch.cos(position[:, 1::2])
        return torch.cat([pe_sin, pe_cos], dim=-1)

    def forward(self, x, t, label_1, label_2):
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t)
        t += self.label_emb_1(label_1) + self.label_emb_2(label_2)

        x = self.proj(x)
        x = x + t
        return self.net(x)


#%% 
# two class lightning diffusion
class TwoClassTabDiffusion(pl.LightningModule):

    def __init__(
        self, 
        model, 
    ) -> None: 
        super().__init__()
        
        self.model = model
        self.diffusion = Diffusion(noise_steps=1000)
        self.mse = nn.MSELoss()
        self.save_hyperparameters()  # Save hyperparameters

    def forward(self, x, t, label_1, label_2):
        return self.model(x, t, label_1, label_2)

    def training_step(self, batch, batch_idx):
        x, labels_1, labels_2 = batch

        t = self.diffusion.sample_timesteps(x.shape[0])
        t = t.to(self.device)
        x_t, noise = self.diffusion.noise_data(x, t)
        if np.random.random() < 0.1:
            labels = None
        predicted_noise = self.forward(x_t, t, labels_1, labels_2)
        loss = self.mse(noise, predicted_noise)
        self.log('loss', loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        return optimizer




#%%
# Convert to double class labels and dataloader
labels = np.load(LABEL_DIR)
m = LabelMap(range(8))  # Updated to handle 8 perturbations → 37 classes
m.tb

#%%
convert_label_dict = {
    0: 0,        # Perturbation 0
    1: 1,        # Perturbation 1
    2: 2,        # Perturbation 2
    3: 3,        # Perturbation 3
    4: 4,        # Perturbation 4
    5: 5,        # Perturbation 5
    6: 6,        # Perturbation 6
    7: 7,        # Perturbation 7
    'control': 8,  # Control -> Empty
    'empty': 8,  # Empty
}

#%%
# create double class labels
label_1 = []
label_2 = []
for lab in labels:
    label_name = m.tb[lab]
    if label_name[0] == 'control':
        label_1.append(convert_label_dict['empty'])
        label_2.append(convert_label_dict['empty'])
    elif len(label_name) == 1:
        label_1.append(convert_label_dict[label_name[0]])
        label_2.append(convert_label_dict['empty'])
    elif len(label_name) == 2:
        label_1.append(convert_label_dict[label_name[0]])
        label_2.append(convert_label_dict[label_name[1]])

#%%
label_string_dict = {
    0: 'pert_0',
    1: 'pert_1',
    2: 'pert_2',
    3: 'pert_3',
    4: 'pert_4',
    5: 'pert_5',
    6: 'pert_6',
    7: 'pert_7',
    8: 'empty'
}

#%%
# view
label_string_1 = [label_string_dict[lab] for lab in label_1]
label_string_2 = [label_string_dict[lab] for lab in label_2]

a = pd.DataFrame({
    'label_1': label_1,  
    'label_string_1': label_string_1,
    'label_2': label_2,
    'label_string_2': label_string_2})
a.groupby(['label_1', 'label_2', 'label_string_1', 'label_string_2']).size()

#%%
emb = np.load(EMBEDDING_FILE)
print(emb.shape)

#%%
class TwoClassDatasetEmbeddings(torch.utils.data.Dataset):
    def __init__(self, emb, pert_1, pert_2):
        self.emb = emb
        self.pert_1 = pert_1
        self.pert_2 = pert_2

    def __len__(self):
        return len(self.emb)

    def __getitem__(self, idx):
        pixel = self.emb[idx]
        pert1 = self.pert_1[idx]
        pert2 = self.pert_2[idx]
        return pixel, pert1, pert2

ds = TwoClassDatasetEmbeddings(emb, label_1, label_2)
dl = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)


#%%
mlp = TwoClassMLP(in_dim = EMB_DIM, num_classes=NUM_CLASSES)
model = TwoClassTabDiffusion(model=mlp)
model.eval()

#%%
# Create checkpoint callback and wandb logger
now = datetime.now().strftime("%m%d_%H%M")
checkpoint_callback = ModelCheckpoint(
    dirpath=f'checkpoints_diffusion_representation_val_high/{now}_latent_{EMB_DIM}',      
    filename='{epoch}-{step}-{loss:.4f}',
    save_top_k=-1,              
    every_n_train_steps=CKPT_EVERY_N_STEPS
)
wandb_logger = WandbLogger(
    project='synthetic-img-representation', 
    entity='elaineng-the-university-of-manchester',  # Fixed entity name
    name=f'{now}_latent_{EMB_DIM}'
    )

#%%
# PyTorch Lightning Trainer with single GPU
trainer = pl.Trainer(
    max_epochs = NUM_EPOCHS,
    logger = wandb_logger,
    log_every_n_steps = 1,
    callbacks = [checkpoint_callback],
    accelerator = 'gpu',
    devices = 1,  # Use single GPU to match SLURM allocation
    # strategy='ddp_find_unused_parameters_true',  # Removed - not needed for single GPU
    # num_nodes = NUM_NODES,  # Removed - not needed for single GPU
)

#%%
trainer.fit(model, dl)
# %%
