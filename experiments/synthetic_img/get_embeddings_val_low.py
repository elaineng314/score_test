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

NUM_CLASSES = 9 # (0: pert 0, 1: pert 1, ..., 7: pert 7, 8: control/empty)
EMB_SIZE = 128
CKPT_EVERY_N_STEPS = 1000

DATA_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/dat_all.npy'

LABEL_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/label_all.npy'

# LOWEST validation loss checkpoints from dates 0829-0830 (epoch 99)
latent_ckpt_pairs = [
    (4, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0830_1242_latent_4/epoch=99-step=11500-val_loss=20.9922.ckpt'),
    (8, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0830_1234_latent_8/epoch=99-step=11500-val_loss=20.6617.ckpt'),
    (16, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0829_0540_latent_16/epoch=99-step=11500-val_loss=17.4904.ckpt'),
    (32, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0829_0616_latent_32/epoch=99-step=11500-val_loss=15.9972.ckpt'),
]

# %%
globals_copy = globals().copy()
for var_name, var_value in globals_copy.items():
    if var_name.isupper():
        print(f'{var_name}: {var_value}')

# %%
class ResNetEncoder(nn.Module):
    def __init__(
        self, 
        latent_dim: int = 128
        ) -> None:
        super(ResNetEncoder, self).__init__()
        self.latent_dim = latent_dim
        self.resnet = resnet18(pretrained=False)
        self.resnet.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        self.fc = nn.Linear(in_features, latent_dim)

    def forward(self, x):
        x = self.resnet(x)
        latent = self.fc(x)
        return latent

#%%
class ClassifierModel(pl.LightningModule):
    def __init__(
        self,     
        latent_dim: int = 4,
        n_classes: int = 37,
        **kwargs
        ) -> None:
        super(ClassifierModel, self).__init__()


        self.loss = nn.CrossEntropyLoss()
        self.encoder = ResNetEncoder(latent_dim=latent_dim)
        self.n_classes = n_classes
        self.latent_dim = latent_dim
        self.logit = nn.Linear(latent_dim, n_classes)
    
    def forward(self, x):
        latent = self.encoder(x)
        logit = self.logit(latent)
        return logit

    def training_step(self, batch, batch_idx):
        x, labels = batch  
        x = self.forward(x)
        loss = self.loss(x, labels)
        self.log('train_loss', loss)

        return loss

    def validation_step(self, batch, batch_idx):
        x, labels = batch
        x = self.forward(x)

        val_loss = self.loss(x, labels)
        labels_cpu = labels.cpu()
        preds_cpu = x.argmax(dim=1).cpu()
        val_acc = accuracy_score(labels_cpu, preds_cpu)

        self.log('val_loss', val_loss, prog_bar=True)
        self.log('val_acc', val_acc, prog_bar=True)

        return val_loss


    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3)


#%%
# Load and preprocess data once
pixels = np.load(DATA_DIR)
pixels = pixels.transpose(0, 3, 1, 2) # (n, 32, 32, 3) -> (n, 3, 32, 32)
pixels = pixels / 255.0
pixels = pixels.astype(np.float32)
dl = DataLoader(pixels, batch_size=4096, num_workers=8, shuffle=False)

device = 'cpu'  # Force CPU usage
print(f"Using device: {device}")

for LATENT_DIM, CLASSIFIER_CKPT in latent_ckpt_pairs:
    print(f"Processing latent_dim={LATENT_DIM}")
    try:
        ckpt = torch.load(CLASSIFIER_CKPT, map_location=device)
        classifier = ClassifierModel(latent_dim=LATENT_DIM, n_classes=37)
        classifier.load_state_dict(ckpt['state_dict'])
        encoder = classifier.encoder.to(device)
        encoder.eval()

        embeddings = []
        for p in tqdm(dl, desc=f"Extracting embeddings for latent_dim={LATENT_DIM}"):
            with torch.no_grad():
                p = p.to(device)
                emb = encoder(p)
                embeddings.append(emb.cpu())
        embeddings = torch.cat(embeddings)
        os.makedirs('embeddings_val_low', exist_ok=True)
        file = f'embeddings_val_low/embeddings_{LATENT_DIM}.npy'
        np.save(file, embeddings.numpy())
        print(f"Saved embeddings for latent_dim={LATENT_DIM} to {file}")
    except Exception as e:
        print(f"Error processing latent_dim={LATENT_DIM}: {str(e)}")
        continue

print("Embedding extraction completed!")