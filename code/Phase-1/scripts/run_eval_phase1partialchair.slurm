#!/bin/bash
#SBATCH --job-name=eval_phase1partial_chair
#SBATCH --output=eval_phase1partial_chair_%j.out
#SBATCH --error=eval_phase1partial_chair_%j.err
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

cd /home/s445541/myphase1project
source bin/activate

echo "Job running on node: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"
python -c "import torch; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

DATA_ROOT=/data/42-julia-hpc-ai-patternrec/s445541/datasets/ChairV2
PAIRS_TEST=${DATA_ROOT}/pairs_test.csv
CKPT=phase1_sbir/outputs/chair/ckpt_epoch_150.pth

srun python phase1_sbir/src/eval_phase1partialchair.py \
  --data_root ${DATA_ROOT} \
  --pairs_csv ${PAIRS_TEST} \
  --ckpt ${CKPT} \
  --partial_frac 0.7 \
  --gpu 0
