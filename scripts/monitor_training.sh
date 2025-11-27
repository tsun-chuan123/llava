#!/bin/bash

# 訓練監控腳本 - 計算預估完成時間

NODE=${1:-hgpn41}
LOG_FILE="training_monitor.log"

echo "========================================"
echo "LLaVA 訓練監控"
echo "========================================"
echo "監控節點: $NODE"
echo "時間: $(date)"
echo "========================================"
echo ""

# 檢查 GPU 使用
echo "📊 GPU 使用狀況:"
ssh $NODE 'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv'
echo ""

# 檢查訓練進程
echo "🔄 訓練進程:"
ssh $NODE 'ps aux | grep "train_mem.py" | grep -v grep | awk "{print \$2, \$3, \$4, \$10, \$11}"'
echo ""

# 檢查最新的 checkpoint
echo "💾 Checkpoint 狀態:"
if [ -d "./checkpoints/llava-gptoss-20b-pretrain" ]; then
    ls -lht ./checkpoints/llava-gptoss-20b-pretrain/ | head -10
else
    echo "尚未生成 checkpoint"
fi
echo ""

# 檢查 TensorBoard 日誌
echo "📈 訓練進度 (最近10行):"
if [ -d "./checkpoints/llava-gptoss-20b-pretrain/runs" ]; then
    # 嘗試從 TensorBoard events 文件獲取信息
    find ./checkpoints/llava-gptoss-20b-pretrain -name "events.out.tfevents*" -exec ls -lh {} \;
fi

# 查看最新的訓練日誌（如果在 sbatch 模式）
if [ -d "./logs" ]; then
    LATEST_LOG=$(ls -t logs/pretrain_*.out 2>/dev/null | head -1)
    if [ -n "$LATEST_LOG" ]; then
        echo ""
        echo "📝 最新訓練日誌 (最後 20 行):"
        tail -20 "$LATEST_LOG"
    fi
fi

echo ""
echo "========================================"
echo "提示: 每 5 分鐘執行一次此腳本來監控進度"
echo "使用方法: watch -n 300 bash scripts/monitor_training.sh"
echo "========================================"
