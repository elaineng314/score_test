#!/usr/bin/env python3

"""
Extract embeddings using HIGH validation loss classifier checkpoints.
This script complements get_embeddings.py (which uses low val loss checkpoints)
to compare the effect of classifier quality on downstream embedding analysis.

All checkpoints selected are from epoch 99 from dates 0829-0830.
"""

import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from tqdm import tqdm
import torch.nn as nn
from torchvision.models import resnet18
from sklearn.metrics import accuracy_score

# Add the path to the parent directory to import the data module
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/utils')
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball')

# Constants
NUM_CLASSES = 9 # (0: pert 0, 1: pert 1, ..., 7: pert 7, 8: control/empty)
DATA_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/dat_all.npy'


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


def main():
    """Extract embeddings for all latent dimensions using HIGH validation loss checkpoints."""
    
    # HIGHEST validation loss checkpoints from dates 0829-0830 (epoch 99)
    # You can manually update these paths as needed
    latent_ckpt_pairs = [
        (4, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0830_1108_latent_4/epoch=99-step=11500-val_loss=37.6874.ckpt'),
        (8, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0830_1248_latent_8/epoch=99-step=11500-val_loss=22.7789.ckpt'),
        (16, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0829_0449_latent_16/epoch=99-step=11500-val_loss=19.2443.ckpt'),
        (32, '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_classifier/0829_0532_latent_32/epoch=99-step=11500-val_loss=19.1651.ckpt'),
    ]
    
    # Load and preprocess data once
    pixels = np.load(DATA_DIR)
    pixels = pixels.transpose(0, 3, 1, 2) # (n, 32, 32, 3) -> (n, 3, 32, 32)
    pixels = pixels / 255.0
    pixels = pixels.astype(np.float32)
    dl = DataLoader(pixels, batch_size=4096, num_workers=8, shuffle=False)

    device = 'cpu'  # Force CPU usage
    print(f"Using device: {device}")
    
    # Create output directory for high val loss embeddings
    os.makedirs('embeddings_val_high', exist_ok=True)
    
    print("=" * 60)
    print("EXTRACTING EMBEDDINGS USING HIGH VALIDATION LOSS CHECKPOINTS")
    print("=" * 60)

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
            
            file = f'embeddings_val_high/embeddings_{LATENT_DIM}.npy'
            np.save(file, embeddings.numpy())
            print(f"Saved HIGH val loss embeddings for latent_dim={LATENT_DIM} to {file}")
        except Exception as e:
            print(f"Error processing latent_dim={LATENT_DIM}: {str(e)}")
            continue

    print("\n" + "=" * 60)
    print("HIGH VALIDATION LOSS EMBEDDING EXTRACTION COMPLETED")
    print("=" * 60)
    print("Checkpoint details used:")
    for latent_dim, ckpt_path in latent_ckpt_pairs:
        val_loss = ckpt_path.split('val_loss=')[1].split('.ckpt')[0]
        checkpoint_name = ckpt_path.split('/')[-2]
        print(f"  Latent {latent_dim}: {checkpoint_name} (val_loss={val_loss})")


if __name__ == "__main__":
    main()
