#!/bin/bash
#SBATCH --job-name=llava-pretrain      # 作業名稱
#SBATCH --account=ACD114147            # 帳號
#SBATCH --partition=normal2            # 分區
#SBATCH --gres=gpu:2                   # 請求 2 張 GPU
#SBATCH --time=12:00:00                # 時間限制 12 小時
#SBATCH --nodes=1                      # 使用 1 個節點
#SBATCH --ntasks=1                     # 1 個任務
#SBATCH --cpus-per-task=8              # 每個任務 8 個 CPU
#SBATCH --output=logs/pretrain_%j.out  # 標準輸出 (%j 會被替換為 job ID)
#SBATCH --error=logs/pretrain_%j.err   # 標準錯誤

# 創建日誌目錄
mkdir -p logs

echo "=========================================="
echo "SLURM Job Information"
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Job Name: ${SLURM_JOB_NAME}"
echo "Node: ${SLURM_NODELIST}"
echo "Start Time: $(date)"
echo "=========================================="
echo ""

# 進入專案目錄
cd /home/u3679051/llava

# 在 Singularity 容器中執行訓練腳本
singularity exec --nv ~/gptoss.sif bash -c "
    cd /home/u3679051/llava
    source scripts/setup_env.sh
    bash scripts/v1_5/pretrain_gptoss.sh
"

echo ""
echo "=========================================="
echo "Job Completed"
echo "End Time: $(date)"
echo "=========================================="
