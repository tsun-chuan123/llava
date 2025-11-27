#!/bin/bash
#SBATCH --job-name=llava-full          # 作業名稱
#SBATCH --account=ACD114147            # 帳號
#SBATCH --partition=normal2            # 分區
#SBATCH --gres=gpu:2                   # 請求 2 張 GPU
#SBATCH --time=24:00:00                # 時間限制 24 小時 (完整流程)
#SBATCH --nodes=1                      # 使用 1 個節點
#SBATCH --ntasks=1                     # 1 個任務
#SBATCH --cpus-per-task=8              # 每個任務 8 個 CPU
#SBATCH --output=logs/full_pipeline_%j.out  # 標準輸出
#SBATCH --error=logs/full_pipeline_%j.err   # 標準錯誤

# 創建日誌目錄
mkdir -p logs

echo "=========================================="
echo "LLaVA GPT-OSS 完整訓練流程"
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start Time: $(date)"
echo "=========================================="
echo ""

# 進入專案目錄
cd /home/u3679051/llava

# 在 Singularity 容器中執行完整流程
singularity exec --nv ~/gptoss.sif bash -c "
    cd /home/u3679051/llava
    source scripts/setup_env.sh
    
    echo '=========================================='
    echo '階段 1: 預訓練 (Projector Only)'
    echo '=========================================='
    bash scripts/v1_5/pretrain_gptoss.sh
    
    if [ \$? -ne 0 ]; then
        echo '預訓練失敗！'
        exit 1
    fi
    
    echo ''
    echo '=========================================='
    echo '階段 2: 微調 (Full Model)'
    echo '=========================================='
    bash scripts/v1_5/finetune_gptoss.sh
    
    if [ \$? -ne 0 ]; then
        echo '微調失敗！'
        exit 1
    fi
    
    echo ''
    echo '=========================================='
    echo '訓練完成！'
    echo '=========================================='
"

echo ""
echo "=========================================="
echo "Job Completed"
echo "End Time: $(date)"
echo "=========================================="
