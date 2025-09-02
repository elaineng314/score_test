#%% 
# imports
import os
import copy
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch import optim
import logging
import torch.nn.functional as F

import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl

import os
import torch
import torchvision
from PIL import Image
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
import pandas as pd
import os
import wandb
import datetime
import zarr
import pyarrow.parquet as pq
import seaborn as sns

## from photosynthetic.training.data.datasets import ZarrLoader
## from photosynthetic.training.transforms.transforms import ZarrCrop
from typing import Tuple
import pickle
import seaborn as sns
import sys
import random
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import scipy

# Score
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test')
#from evaluation.fisher import exact_fisher_divergence_norms
#from utils.modelling import Normalizer, count_parameters
#from utils.plotting import plot_generated_images, plot_actual_images, plot_channels, convert_tensor_to_rgb
#from utils.data import CellImageDataSet, gather_collate_fn
import torch

# Diffusion
from diffusers import DDPMScheduler, UNet2DModel
from torch_ema import ExponentialMovingAverage as EMA

# Ball dataset
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test')
from experiments.ball.datamodule import Balldata, LabelMap
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm as tqdm
import pickle

# Parallelization
# import submitit
import time

# Visualization
import seaborn as sns
import matplotlib.pyplot as plt

# KSD
import sys
sys.path.append('/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test')
from evaluation.ksd_np import ksdagg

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
EMB_SIZE = 32
CKPT_EVERY_N_STEPS = 500

DATA_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/dat_all.npy'
LABEL_DIR = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/experiments/ball/data/obs/label_all.npy'

#%%
EMB_DIM = 4
EMBEDDING_FILE = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/embeddings_val_high/embeddings_4.npy'
CKPT_PATH = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_diffusion_representation_val_high/0830_1929_latent_4/epoch=75-step=11000-loss=0.4590.ckpt'

#%%
#EMB_DIM = 8
#EMBEDDING_FILE = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/embeddings/embeddings_8.npy'
#CKPT_PATH = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_diffusion_representation/0730_1642_latent_8/epoch=74-step=8000-loss=0.3439.ckpt'

#%%
#EMB_DIM = 16
#EMBEDDING_FILE = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/embeddings/embeddings_16.npy'
#CKPT_PATH = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_diffusion_representation/0730_1644_latent_16/epoch=74-step=8000-loss=0.2170.ckpt'

#%%
#EMB_DIM = 32
#EMBEDDING_FILE = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/embeddings/embeddings_32.npy'
#CKPT_PATH = '/mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test/checkpoints_diffusion_representation/0730_1646_latent_32/epoch=83-step=9000-loss=0.1392.ckpt'

#%%
#EMB_DIM = 384
#EMBEDDING_FILE = '/mnt/ps/home/CORP/jana.osea/project/score-estimators/experiments/synthetic_img/embeddings/embeddings_384.npy'
#CKPT_PATH = '/mnt/ps/home/CORP/jana.osea/project/score-estimators/experiments/synthetic_img/checkpoints_diffusion_representation/0911_1117_latent_384/epoch=13185-step=356000-loss=0.7317.ckpt'


#%%
#EMB_DIM = 192
#EMBEDDING_FILE = '/mnt/ps/home/CORP/jana.osea/project/score-estimators/experiments/synthetic_img/embeddings/embeddings_192.npy'
#CKPT_PATH = '/mnt/ps/home/CORP/jana.osea/project/score-estimators/experiments/synthetic_img/checkpoints_diffusion_representation/0911_1347_latent_192/epoch=333-step=9000-loss=0.5527.ckpt'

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
labels = np.load(LABEL_DIR)
emb = np.load(EMBEDDING_FILE)

#%%
m = LabelMap(range(8))
m.tb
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

label_1 = np.array(label_1)
label_2 = np.array(label_2)

#%%
# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mlp = TwoClassMLP(in_dim=EMB_DIM, num_classes=NUM_CLASSES)
model = TwoClassTabDiffusion.load_from_checkpoint(CKPT_PATH, model=mlp)
model = model.to(device)
model.eval()

#%%
dbl_intervene = [(0,1), (0,2), (0,3), (0,4), (0,5), (0,6), (0,7), 
                 (1,2), (1,3), (1,4), (1,5), (1,6), (1,7),
                 (2,3), (2,4), (2,5), (2,6), (2,7),
                 (3,4), (3,5), (3,6), (3,7),
                 (4,5), (4,6), (4,7),
                 (5,6), (5,7),
                 (6,7)]
sgl_intervene = [0, 1, 2, 3, 4, 5, 6, 7]

# %%
m = LabelMap(range(8))
idx_to_lab = m.tb
lab_to_idx = {v: k for k, v in idx_to_lab.items()}
emb = np.load(EMBEDDING_FILE)
labels = np.load(LABEL_DIR)

# %% ========================================
# KSD RESULT AT TIME T
# ===========================================
ksd_results = pd.DataFrame()
for intervene in dbl_intervene:
    idx = lab_to_idx[intervene]
    filt = labels == idx
    
    n = 1000
    xs = emb[filt]
    np.random.seed(42)
    sub_idx = np.random.choice(len(xs), size=n, replace=False)
    xs = xs[sub_idx]
    distances = scipy.spatial.distance.cdist(xs, xs,  'euclidean')
    distances = distances[distances > 0]
    med = np.median(distances)
    bandwidth = np.array([med, med*1e3, med*1e6, med*1e12])
    
    i, j = intervene
    i = torch.tensor([i] * n).to(device)
    j = torch.tensor([j] * n).to(device)
    ctrl = torch.tensor([8] * n).to(device)

    t = torch.tensor([500] * n).to(device)

    xs = torch.tensor(xs).to(device)
    score_model = lambda x: \
        model(x, t, i, ctrl) +\
        model(x, t, j, ctrl) -\
        model(x, t, ctrl, ctrl)
    score_xs = score_model(xs)
    

    idx, result = ksdagg(
        xs.detach().cpu().numpy(),         # data
        score_xs.detach().cpu().numpy(),   # score
        bandwidths = bandwidth,            # bandwidth
        return_dictionary = True,          # return dictionary
    )
    
    
    new_rec = pd.DataFrame(result)
    new_rec = new_rec[[col for col in new_rec.columns if 'Single' in col]].T
    new_rec['intervene'] = f'{i[0].item()},{j[0].item()}'
    new_rec['agg'] = result['KSDAgg test reject']
    ksd_results = pd.concat([ksd_results, new_rec])
     
ksd_results.groupby('intervene').mean()

# Save raw KSD results for ROC analysis
os.makedirs('results_val_high', exist_ok=True)
ksd_results.to_csv(f'results_val_high/ksd_raw_results_embdim{EMB_DIM}.csv', index=False)

#%%
ksd_matrix = torch.zeros((len(sgl_intervene), len(sgl_intervene)))
for intervene in dbl_intervene:

    i, j = sorted(list(intervene))
    res_filt = ksd_results[ksd_results['intervene'] == f'{i},{j}']
    ksd_matrix[i, j] = res_filt['KSD'].mean()
ksd_matrix[ksd_matrix == 0] = float('nan')

plt.imshow(ksd_matrix, cmap='viridis')
plt.xticks(range(len(sgl_intervene)), sgl_intervene)
plt.yticks(range(len(sgl_intervene)), sgl_intervene)
plt.imshow(ksd_matrix, cmap='viridis')
plt.title('KSD Test Statistic Between Pairs of Synthetic Interventions')

os.makedirs('results_val_high', exist_ok=True)
plt.imshow(ksd_matrix, cmap='viridis')
plt.xticks(range(len(sgl_intervene)), ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'])
plt.yticks(range(len(sgl_intervene)), ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'])
plt.imshow(ksd_matrix, cmap='viridis')
plt.colorbar()
plt.title(f'KSD Using Embeddings, EMB_DIM={EMB_DIM}')
plt.savefig(f'results_val_high/ksd_matrix_embdim{EMB_DIM}.png', bbox_inches='tight')
plt.show()



# %% ========================================
# PREPARE ROC CLASSIFICATION DATASET
# ===========================================
# Create binary classification dataset for ROC analysis
# Label 1 = True interaction detected (reject null hypothesis)
# Label 0 = No interaction detected (fail to reject null hypothesis)

roc_dataset = []
for _, row in ksd_results.iterrows():
    roc_dataset.append({
        'intervention_pair': row['intervene'],
        'ksd_score': row['KSD'],
        'ksd_quantile': row['KSD quantile'],
        'p_value_threshold': row['p-value threshold'],
        'interaction_detected': int(row['agg']),  # 1 if interaction detected, 0 if not
        'embedding_dimension': EMB_DIM
    })

roc_df = pd.DataFrame(roc_dataset)
results_dir = 'results_val_high'
roc_df.to_csv(f'{results_dir}/roc_classification_data_embdim{EMB_DIM}.csv', index=False)

print(f"ROC dataset saved for EMB_DIM={EMB_DIM}")
print(f"Total samples: {len(roc_df)}")
print(f"Interactions detected: {roc_df['interaction_detected'].sum()}")
print(f"No interactions: {len(roc_df) - roc_df['interaction_detected'].sum()}")
print(f"Detection rate: {roc_df['interaction_detected'].mean():.3f}")

# %% ========================================
# ERROR RATE OVER TIME
# ===========================================
#%%
ksd_results = pd.DataFrame()
timesteps = np.arange(0, 1001, 100)

#%%
for time in tqdm(timesteps):
    for intervene in dbl_intervene:
        idx = lab_to_idx[intervene]
        filt = labels == idx
        
        n = 1000
        xs = emb[filt]
        np.random.seed(42)
        sub_idx = np.random.choice(len(xs), size=n, replace=False)
        xs = xs[sub_idx]
        distances = scipy.spatial.distance.cdist(xs, xs,  'euclidean')
        distances = distances[distances > 0]
        med = np.median(distances)
        bandwidth = np.array([med, med*1e3, med*1e6, med*1e12])
        
        i, j = intervene
        i = torch.tensor([i] * n).to(device)
        j = torch.tensor([j] * n).to(device)
        ctrl = torch.tensor([8] * n).to(device)

        t = torch.tensor([time] * n).to(device)

        xs = torch.tensor(xs).to(device)
        score_model = lambda x: \
            model(x, t, i, ctrl) +\
            model(x, t, j, ctrl) -\
            model(x, t, ctrl, ctrl)
        score_xs = score_model(xs)
        

        idx, result = ksdagg(
            xs.detach().cpu().numpy(),         # data
            score_xs.detach().cpu().numpy(),   # score
            bandwidths = bandwidth,            # bandwidth
            return_dictionary = True,          # return dictionary
        )
        
        
        new_rec = pd.DataFrame(result)
        new_rec = new_rec[[col for col in new_rec.columns if 'Single' in col]].T
        new_rec['t'] = time
        new_rec['intervene'] = f'{i[0].item()},{j[0].item()}'
        new_rec['agg'] = result['KSDAgg test reject']
        ksd_results = pd.concat([ksd_results, new_rec])
        
    ksd_results.groupby('intervene').mean()

# Save raw KSD results for ROC analysis
os.makedirs('results_val_high', exist_ok=True)
ksd_results.to_csv(f'results_val_high/ksd_raw_results_embdim{EMB_DIM}.csv', index=False)
# %%
ksd_results

# %%
ksd_results[ksd_results['t'] == 500].groupby('intervene').mean()

# %% ========================================
# VIOLIN/STRIP PLOT (Matching supervisor's example)
# ===========================================

# First, calculate KSD for single interventions vs control (No Interaction baseline)
print("Calculating KSD for single interventions vs control...")

single_intervention_ksd = pd.DataFrame()
timesteps_subset = [0, 200, 400, 600, 800, 1000]  # Use subset for faster computation

for time in tqdm(timesteps_subset):
    for single_int in sgl_intervene:
        # Get data for single intervention
        single_tuple = tuple([single_int])  # Convert to tuple format
        if single_tuple in lab_to_idx:
            idx = lab_to_idx[single_tuple]
            filt = labels == idx
            
            if np.sum(filt) >= 1000:  # Ensure we have enough data
                n = 1000
                xs = emb[filt]
                np.random.seed(42)
                sub_idx = np.random.choice(len(xs), size=n, replace=False)
                xs = xs[sub_idx]
                
                # Calculate bandwidth
                distances = scipy.spatial.distance.cdist(xs, xs, 'euclidean')
                distances = distances[distances > 0]
                med = np.median(distances)
                bandwidth = np.array([med, med*1e3, med*1e6, med*1e12])
                
                # Setup tensors
                single_tensor = torch.tensor([single_int] * n).to(device)
                ctrl = torch.tensor([8] * n).to(device)
                t_tensor = torch.tensor([time] * n).to(device)
                xs_tensor = torch.tensor(xs).to(device)
                
                # Score model for single intervention vs control
                score_model = lambda x: model(x, t_tensor, single_tensor, ctrl) - model(x, t_tensor, ctrl, ctrl)
                score_xs = score_model(xs_tensor)
                
                # Calculate KSD
                idx_result, result = ksdagg(
                    xs.detach().cpu().numpy() if torch.is_tensor(xs) else xs,
                    score_xs.detach().cpu().numpy(),
                    bandwidths=bandwidth,
                    return_dictionary=True,
                )
                
                # Store result
                new_rec = pd.DataFrame(result)
                new_rec = new_rec[[col for col in new_rec.columns if 'Single' in col]].T
                new_rec['t'] = time
                new_rec['intervene'] = f'{single_int}_vs_control'
                new_rec['agg'] = result['KSDAgg test reject']
                new_rec['category'] = 'No Interaction'
                single_intervention_ksd = pd.concat([single_intervention_ksd, new_rec])

# Prepare data for violin plot
plot_data = []

# Add interaction data (double interventions)
interaction_data = ksd_results[ksd_results['t'].isin(timesteps_subset)].copy()
interaction_data['category'] = 'Interaction'
for _, row in interaction_data.iterrows():
    plot_data.append({
        'Category': 'Interaction',
        'KSD_score': row['KSD'],
        'Pair': row['intervene']
    })

# Add no interaction data (single interventions vs control)
for _, row in single_intervention_ksd.iterrows():
    plot_data.append({
        'Category': 'No Interaction',
        'KSD_score': row['KSD'],
        'Pair': row['intervene']
    })

# Convert to DataFrame
plot_df = pd.DataFrame(plot_data)

# Create the violin plot matching supervisor's example
plt.figure(figsize=(8, 10))

# Get data for each category
interaction_data = plot_df[plot_df['Category'] == 'Interaction']['KSD_score'].values
no_interaction_data = plot_df[plot_df['Category'] == 'No Interaction']['KSD_score'].values

# Create violin plots
positions = [0, 1]
violin_parts = plt.violinplot([interaction_data, no_interaction_data], 
                              positions=positions, widths=0.4, 
                              showmeans=False, showmedians=False)

# Customize violin colors
colors = ['lightblue', 'lightcoral']
for i, pc in enumerate(violin_parts['bodies']):
    pc.set_facecolor(colors[i])
    pc.set_alpha(0.6)

# Add strip plots (individual points) with jitter
for i, (category, data) in enumerate([(0, interaction_data), (1, no_interaction_data)]):
    x_values = np.random.normal(category, 0.04, len(data))
    plt.scatter(x_values, data, alpha=0.6, s=15, color='black')

# Add mean lines
mean_interaction = np.mean(interaction_data)
mean_no_interaction = np.mean(no_interaction_data)
plt.plot([0-0.15, 0+0.15], [mean_interaction, mean_interaction], 'r-', linewidth=2)
plt.plot([1-0.15, 1+0.15], [mean_no_interaction, mean_no_interaction], 'r-', linewidth=2)

# Add annotations for outliers
# Highlight highest interaction pair
max_interaction_idx = plot_df[plot_df['Category'] == 'Interaction']['KSD_score'].idxmax()
max_interaction_pair = plot_df.loc[max_interaction_idx, 'Pair']
max_interaction_value = plot_df.loc[max_interaction_idx, 'KSD_score']

plt.annotate(f'{max_interaction_pair}', 
             xy=(0, max_interaction_value), 
             xytext=(0.3, max_interaction_value + 2),
             arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
             fontsize=10, ha='left')

# Add green circle around no interaction group (like supervisor's example)
circle = plt.Circle((1, mean_no_interaction), radius=0.3, 
                   fill=False, color='green', linewidth=3, alpha=0.7)
plt.gca().add_patch(circle)

# Add arrow pointing to the circle
plt.annotate('Lower baseline\nKSD scores', 
             xy=(1.3, mean_no_interaction), 
             xytext=(1.5, mean_no_interaction - 3),
             arrowprops=dict(arrowstyle='->', color='green', lw=2),
             fontsize=10, ha='left', color='green')

# Formatting
plt.xlim(-0.5, 1.8)
plt.xticks([0, 1], ['Interaction', 'No Interaction'])
plt.ylabel('KSD score')
plt.title(f'KSD Score Distribution: Interaction vs No Interaction (EMB_DIM={EMB_DIM})')
plt.grid(True, alpha=0.3, axis='y')

# Add subtitle
plt.text(0.5, plt.ylim()[1] * 0.95, 'Baselines', ha='center', fontsize=12, 
         transform=plt.gca().transData)

plt.tight_layout()
plt.savefig(f'results_val_high/ksd_violin_comparison_embdim{EMB_DIM}.png', bbox_inches='tight', dpi=300)
plt.show()

# %%
