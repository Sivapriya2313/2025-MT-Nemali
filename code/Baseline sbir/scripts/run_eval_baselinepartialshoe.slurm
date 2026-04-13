#!/bin/bash
#SBATCH --job-name=eval_baselinepartial_shoe
#SBATCH --output=eval_baselinepartial_shoe_%j.out
#SBATCH --error=eval_baselinepartial_shoe_%j.err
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

DATA_ROOT=/data/42-julia-hpc-ai-patternrec/s445541/datasets/ShoeV2
PAIRS_TEST=${DATA_ROOT}/pairs_test.csv
CKPT=baseline_sbir/outputs/shoe/ckpt_epoch_50.pth

srun python scripts/evaluate_retrieval_partialshoev2.py \
  --data_root ${DATA_ROOT} \
  --pairs_csv ${PAIRS_TEST} \
  --ckpt ${CKPT} \
  --gpu 0
