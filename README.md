
## GitHub Repository

[score_test on GitHub](https://github.com/elaineng314/score_test)

# Evaluating Tests for Pairwise Interactions in Synthetic Data

*Author: Ng Ming Hui*

*Student ID: 14158576*

*Supervised by: Jason Hartford*

*Project Duration: (Mar-Sept 2025)*


This repository contains all the experiments for the "Evaluating Tests for Pairwise Interactions in Synthetic Data" Extended Research Project report to be submitted to the University of Manchester. 


### Repository structure 

```
README.md                  # Project overview and instructions

run_all.sh                 # Script to run all experiments

checkpoints_classifier/    # Classifier model checkpoints
	├── 0829_0359_latent_16/ # Checkpoints for latent dim 16
	├── 0829_0406_latent_32/ # Checkpoints for latent dim 32
	├── ...                  # Other checkpoint folders

checkpoints_diffusion_representation_val_high/ # Diffusion model checkpoints (validation, high)
	├── 0830_1929_latent_4/  # Checkpoints for latent dim 4
	├── 0830_1931_latent_8/  # Checkpoints for latent dim 8
	├── ...                  # Other checkpoint folders

checkpoints_diffusion_representation_val_low/  # Diffusion model checkpoints (validation, low)
	├── 0830_1921_latent_4/  # Checkpoints for latent dim 4
	├── 0830_1923_latent_8/  # Checkpoints for latent dim 8
	├── ...                  # Other checkpoint folders

embeddings_val_high/       # Embeddings for validation (high)
	├── embeddings_4.npy     # Embeddings, latent dim 4
	├── embeddings_8.npy     # Embeddings, latent dim 8
	├── embeddings_16.npy    # Embeddings, latent dim 16
	├── embeddings_32.npy    # Embeddings, latent dim 32

embeddings_val_low/        # Embeddings for validation (low)
	├── embeddings_4.npy     # Embeddings, latent dim 4
	├── embeddings_8.npy     # Embeddings, latent dim 8
	├── embeddings_16.npy    # Embeddings, latent dim 16
	├── embeddings_32.npy    # Embeddings, latent dim 32

experiments/               # Experiment scripts and results
	├── ball/                # Synthetic data generation
	├── synthetic_img/       # Synthetic image experiments

results_val_high/          # Results for validation (high)
	├── ksd_matrix_embdim4.png      # KSD matrix, latent dim 4
	├── ksd_matrix_embdim8.png      # KSD matrix, latent dim 8
	├── ksd_matrix_embdim16.png     # KSD matrix, latent dim 16
	├── ksd_matrix_embdim32.png     # KSD matrix, latent dim 32
	├── ksd_raw_results_embdim4.csv # Raw KSD results, latent dim 4
	├── ksd_raw_results_embdim8.csv # Raw KSD results, latent dim 8
	├── ksd_raw_results_embdim16.csv# Raw KSD results, latent dim 16
	├── ksd_raw_results_embdim32.csv# Raw KSD results, latent dim 32
	├── ksd_violin_comparison_embdim4.png  # Violin plot, latent dim 4
	├── ksd_violin_comparison_embdim8.png  # Violin plot, latent dim 8
	├── ksd_violin_comparison_embdim16.png # Violin plot, latent dim 16
	├── ksd_violin_comparison_embdim32.png # Violin plot, latent dim 32
	├── roc_classification_data_embdim4.csv    # ROC data, latent dim 4
	├── roc_classification_data_embdim8.csv    # ROC data, latent dim 8
	├── roc_classification_data_embdim16.csv   # ROC data, latent dim 16
	├── roc_classification_data_embdim32.csv   # ROC data, latent dim 32

results_val_low/           # Results for validation (low)
	├── ksd_matrix_embdim4.png      # KSD matrix, latent dim 4
	├── ksd_matrix_embdim8.png      # KSD matrix, latent dim 8
	├── ksd_matrix_embdim16.png     # KSD matrix, latent dim 16
	├── ksd_matrix_embdim32.png     # KSD matrix, latent dim 32
	├── ...                  # Other results files

utils/                     # Utility scripts
	├── ...                  # Other utility files
```

### How to use this repository?

### Installation


Clone the repository. Install all required Python packages using the provided requirements.txt:

```bash
pip install -r requirements.txt
```

### Requirements

- Python 3.8 or higher
- All dependencies are listed in requirements.txt (including numpy, pandas, torch, matplotlib, scikit-learn, pytorch-lightning, wandb, tqdm, torchvision, Pillow, diffusers, torch-ema, pygame, etc.)
- Additional dependencies may be required depending on the experiment scripts

### Running Experiments

Navigate to an experiment directory and run:

```bash
python data_gen.py
python train_classifier.py
python get_embeddings.py
python train_diffusion_embeddings.py
python eval_ksd_embeddings.py
```
Alternatively, use the provided script:

```bash
./run_all.sh
```

### Results

Results are saved in the `results_val_high/` and `results_val_low/` directories. These include KSD matrices, raw results, violin plots, and ROC classification data for different embedding dimensions.

### Contact

For questions or feedback, please contact Ng Ming Hui at [minghui.ng@postgrad.manchester.ac.uk].
