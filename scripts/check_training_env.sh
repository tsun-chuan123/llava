#!/bin/bash

echo "=========================================="
echo "LLaVA 訓練環境檢查"
echo "=========================================="
echo ""

# 1. 檢查 Singularity 映像
echo "1. 檢查 Singularity 映像"
if [ -f ~/gptoss.sif ]; then
    echo "   ✅ gptoss.sif 存在 ($(du -h ~/gptoss.sif | cut -f1))"
else
    echo "   ❌ gptoss.sif 不存在"
    echo "      請執行: singularity pull gptoss.sif docker://tsunchuan/gpt-oss:latest"
fi
echo ""

# 2. 檢查數據
echo "2. 檢查預訓練數據"
DATA_JSON="./playground/data/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json"
DATA_DIR="./playground/data/LLaVA-Pretrain"

if [ -f "$DATA_JSON" ]; then
    echo "   ✅ 數據 JSON 存在"
    echo "      檔案: $DATA_JSON"
else
    echo "   ❌ 數據 JSON 不存在"
    echo "      請執行: bash scripts/v1_5/download_pretrain_data.sh"
fi

if [ -d "$DATA_DIR" ]; then
    IMAGE_COUNT=$(find "$DATA_DIR" -type f \( -name "*.jpg" -o -name "*.png" \) 2>/dev/null | wc -l)
    echo "   📊 圖片數量: $IMAGE_COUNT"
else
    echo "   ❌ 數據目錄不存在: $DATA_DIR"
fi
echo ""

# 3. 檢查必要目錄
echo "3. 檢查目錄結構"
DIRS=("llava/train" "scripts" "checkpoints")
for dir in "${DIRS[@]}"; do
    if [ -d "$dir" ]; then
        echo "   ✅ $dir"
    else
        echo "   ❌ $dir 不存在"
    fi
done
echo ""

# 4. 檢查訓練腳本
echo "4. 檢查訓練腳本"
SCRIPTS=(
    "scripts/v1_5/pretrain_gptoss_sbatch.sh"
    "scripts/v1_5/pretrain_gptoss.sh"
    "scripts/zero2.json"
)
for script in "${SCRIPTS[@]}"; do
    if [ -f "$script" ]; then
        echo "   ✅ $script"
    else
        echo "   ❌ $script 不存在"
    fi
done
echo ""

# 5. 檢查 SLURM 環境
echo "5. 檢查 SLURM 環境"
if command -v sinfo &> /dev/null; then
    echo "   ✅ SLURM 可用"
    echo ""
    echo "   可用分區:"
    sinfo -o "   %P %a %l %D %T" | grep -E "PARTITION|normal2"
else
    echo "   ❌ SLURM 不可用"
fi
echo ""

# 6. 檢查磁碟空間
echo "6. 檢查磁碟空間"
AVAILABLE=$(df -h ~ | tail -1 | awk '{print $4}')
echo "   可用空間: $AVAILABLE"
echo "   建議: 至少需要 500GB (數據 + 模型 + 檢查點)"
echo ""

# 7. 測試 Singularity
echo "7. 測試 Singularity 容器"
if [ -f ~/gptoss.sif ]; then
    echo "   測試 Python 版本:"
    singularity exec ~/gptoss.sif python --version
    echo "   測試 DeepSpeed:"
    singularity exec ~/gptoss.sif python -c "import deepspeed; print(f'   DeepSpeed {deepspeed.__version__}')"
    echo "   測試 PyTorch:"
    singularity exec ~/gptoss.sif python -c "import torch; print(f'   PyTorch {torch.__version__}')"
else
    echo "   ⏭️  跳過 (映像不存在)"
fi
echo ""

echo "=========================================="
echo "檢查完成！"
echo "=========================================="
echo ""
echo "建議操作:"
echo "1. 如果數據不存在，執行: bash scripts/v1_5/download_pretrain_data.sh"
echo "2. 測試訓練: sbatch scripts/v1_5/pretrain_gptoss_sbatch.sh"
echo "3. 查看日誌: tail -f logs/pretrain_*.out"
echo ""
