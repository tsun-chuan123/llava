#!/bin/bash
#SBATCH --job-name=llava-pretrain-interactive
#SBATCH --partition=normal2
#SBATCH --gres=gpu:2
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/interactive_%j.out
#SBATCH --error=logs/interactive_%j.err

# 創建日誌目錄
mkdir -p logs

echo "=========================================="
echo "Interactive Singularity Shell"
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "=========================================="
echo ""
echo "進入 Singularity shell，您可以手動執行訓練命令"
echo "使用 'exit' 離開 shell"
echo ""

# 進入工作目錄並啟動 Singularity shell
cd ${SLURM_SUBMIT_DIR}
singularity shell --nv ~/gptoss.sif
