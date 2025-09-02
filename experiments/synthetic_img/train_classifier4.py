#%%
# MODEL
import numpy as np
import torch
import torch.nn as nn

# Optimize tensor core usage for NVIDIA A2
torch.set_float32_matmul_precision('medium')
from torch.utils.data import DataLoader, Subset
from typing import Optional
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score
from datetime import datetime
from torchvision import transforms

# BALL DATASET
import sys
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball')
#from experiments.ball.datamodule import LabelMap

# HUGGING FACE VISION TRANSFORMER
from torchvision.models import resnet18

#%%
NUM_EPOCHS = 100
BATCH_SIZE = 512
NUM_WORKERS = 8  
CKPT_EVERY_N_STEPS = 500  
NUM_NODES = 1
LATENT_DIM = 4

DATA_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/dat_all.npy'
LABEL_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/label_all.npy'

#%%
class ResNetEncoder(nn.Module):
    def __init__(self, latent_dim: int = 128) -> None:
        super(ResNetEncoder, self).__init__()
        self.latent_dim = latent_dim
        self.resnet = resnet18(weights=None)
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
        
        # Calculate training accuracy
        preds = x.argmax(dim=1)
        acc = (preds == labels).float().mean()
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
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
        # Better optimizer for 37-class classification
        optimizer = torch.optim.AdamW(self.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }

#%%
pixels = np.load(DATA_DIR).astype(np.float32)
pixels = pixels.transpose(0, 3, 1, 2) # (n, 32, 32, 3) -> (n, 3, 32, 32)
pixels = pixels / 255.0
labels = np.load(LABEL_DIR)

# split train and validation datasets
total_samples = len(pixels)
train_samples = int(0.8 * total_samples)
val_samples = total_samples - train_samples

train_pixels = pixels[:train_samples]
train_labels = labels[:train_samples]
val_pixels = pixels[train_samples:]
val_labels = labels[train_samples:]

# create train and validation datasets
train_ds = torch.utils.data.TensorDataset(torch.tensor(train_pixels), torch.tensor(train_labels))
val_ds = torch.utils.data.TensorDataset(torch.tensor(val_pixels), torch.tensor(val_labels))

# create train and validation data loaders
train_dl = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_dl = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# %%
model = ClassifierModel(latent_dim=LATENT_DIM, n_classes=37)

#%%
now = datetime.now().strftime("%m%d_%H%M")
checkpoint_callback = ModelCheckpoint(
    dirpath=f'checkpoints_classifier/{now}_latent_{LATENT_DIM}',
    filename='{epoch}-{step}-{val_loss:.4f}',
    save_top_k=-1,
    every_n_train_steps=CKPT_EVERY_N_STEPS
)

wandb_logger = WandbLogger(
    project='synthetic_img_classifier',
    entity='elaineng-the-university-of-manchester',  
    name=f'{now}_latent_{LATENT_DIM}',
)

#%%
trainer = pl.Trainer(
    max_epochs=NUM_EPOCHS,
    logger=wandb_logger,
    callbacks=[checkpoint_callback],
    log_every_n_steps=1,
    accelerator='gpu',
    devices=1,
    #strategy='ddp',
    #num_nodes=NUM_NODES,
)

# %%
trainer.fit(model, train_dl, val_dl)

# %%