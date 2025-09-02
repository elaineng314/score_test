#!/bin/bash
#SBATCH --job-name=run_all
#SBATCH --output=run_all_%j.log
#SBATCH --error=run_all_%j.err
#SBATCH --time=72:00:00
#SBATCH --partition=gpuA
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

module load cuda/12.6.2

cd /mnt/iusers01/msc-stu/hum-msc-data-sci-2024-2025/t33455mn/score_test


#python -m experiments.ball.data_gen
#python -m experiments.synthetic_img.train_classifier4
#python -m experiments.synthetic_img.train_classifier8
#python -m experiments.synthetic_img.train_classifier16
#python -m experiments.synthetic_img.train_classifier32
#python -m experiments.synthetic_img.get_embeddings_val_low
#python -m experiments.synthetic_img.get_embeddings_val_high
#python -m experiments.synthetic_img.train_diffusion_embeddings4_val_low
#python -m experiments.synthetic_img.train_diffusion_embeddings8_val_low
#python -m experiments.synthetic_img.train_diffusion_embeddings16_val_low
#python -m experiments.synthetic_img.train_diffusion_embeddings32_val_low
#python -m experiments.synthetic_img.train_diffusion_embeddings4_val_high
#python -m experiments.synthetic_img.train_diffusion_embeddings8_val_high
#python -m experiments.synthetic_img.train_diffusion_embeddings16_val_high
#python -m experiments.synthetic_img.train_diffusion_embeddings32_val_high

# KSD Evaluation - Val Low (Good Classifier)
python -m experiments.synthetic_img.eval_ksd_embeddings4_val_low
python -m experiments.synthetic_img.eval_ksd_embeddings8_val_low
python -m experiments.synthetic_img.eval_ksd_embeddings16_val_low
python -m experiments.synthetic_img.eval_ksd_embeddings32_val_low

# KSD Evaluation - Val High (Poor Classifier)
python -m experiments.synthetic_img.eval_ksd_embeddings4_val_high
python -m experiments.synthetic_img.eval_ksd_embeddings8_val_high
python -m experiments.synthetic_img.eval_ksd_embeddings16_val_high
python -m experiments.synthetic_img.eval_ksd_embeddings32_val_high

#python -m experiments.synthetic_img.analyze_roc
