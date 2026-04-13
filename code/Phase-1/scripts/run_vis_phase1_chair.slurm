#!/bin/bash
#SBATCH --job-name=vis_phase1_chair
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/vis_chair_%j.out
#SBATCH --error=logs/vis_chair_%j.err

echo "Running on node: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

# Activate environment
cd /home/s445541/myphase1project
source bin/activate

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Paths (NO SCRATCH)
DATA_ROOT=/data/42-julia-hpc-ai-patternrec/s445541/datasets/ChairV2
PAIRS_TEST=${DATA_ROOT}/pairs_test.csv
CKPT=phase1_sbir/outputs/chair/ckpt_epoch_100.pth
OUT_DIR=phase1_sbir/outputs/chair/vis_top10

mkdir -p logs
mkdir -p ${OUT_DIR}

# Run visualization
srun python phase1_sbir/src/vis_retrieval_phase1.py \
  --data_root ${DATA_ROOT} \
  --pairs_csv ${PAIRS_TEST} \
  --ckpt ${CKPT} \
  --out_dir ${OUT_DIR} \
  --num_vis 10 \
  --topk 10 \
  --gpu 0
