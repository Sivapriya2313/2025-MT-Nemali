#!/bin/bash
#SBATCH --job-name=phase1_shoe
#SBATCH --output=phase1_shoe_%j.out
#SBATCH --error=phase1_shoe_%j.err
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# ===============================
# Environment
# ===============================
cd /home/s445541/myphase1project
source bin/activate

# ===============================
# Debug info
# ===============================
echo "Job running on node: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"
python -c "import torch; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"


# ===============================
# Run PHASE-1 training (Chair)
# ===============================
srun python phase1_sbir/src/train_phase1.py \
  --data_root /data/42-julia-hpc-ai-patternrec/s445541/datasets/ShoeV2 \
  --pairs_csv /data/42-julia-hpc-ai-patternrec/s445541/datasets/ShoeV2/pairs_train.csv \
  --out_dir phase1_sbir/outputs/shoe \
  --batch_size 32 \
  --epochs 100 \
  --lr 1e-4 \
  --img_size 224 \
  --gpu 0 \
  --noise_prob 0.4 \
  --partial_stages 0.1 0.3 0.5 0.7 1.0 \
  --alpha 1.0 \
  --beta 0.5 \
  --gamma 0.1
