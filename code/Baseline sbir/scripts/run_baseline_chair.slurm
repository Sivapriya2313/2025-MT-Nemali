#!/bin/bash
#SBATCH --job-name=baseline_chair
#SBATCH --output=baseline_chair_%j.out
#SBATCH --error=baseline_chair_%j.err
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
# Run baseline training (Chair)
# ===============================
srun python baseline_sbir/src/train_baseline.py \
  --data_root /data/42-julia-hpc-ai-patternrec/s445541/datasets/ChairV2 \
  --pairs_csv /data/42-julia-hpc-ai-patternrec/s445541/datasets/ChairV2/pairs_train.csv \
  --out_dir baseline_sbir/outputs/chair \
  --batch_size 32 \
  --epochs 150 \
  --gpu 0

