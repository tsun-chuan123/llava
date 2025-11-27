#!/bin/bash

# 監控 LLaVA Finetune 訓練狀態

NODE="hgpn39"
OUTPUT_DIR="/home/u3679051/llava/checkpoints/llava-gptoss-20b-finetune"

echo "=========================================="
echo "LLaVA Finetune 訓練監控"
echo "=========================================="
echo ""

# 1. 檢查 GPU 狀態
echo "📊 GPU 使用情況:"
ssh $NODE "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits" | \
    awk -F', ' '{printf "  GPU %s: %s | Util: %s%% | Memory: %s/%s MB | Temp: %s°C\n", $1, $2, $3, $4, $5, $6}'
echo ""

# 2. 檢查訓練進程
echo "🔄 訓練進程狀態:"
PROCESS_COUNT=$(ssh $NODE "ps aux | grep 'train_mem.py' | grep -v grep | wc -l")
if [ $PROCESS_COUNT -gt 0 ]; then
    echo "  ✅ 訓練進程運行中 ($PROCESS_COUNT 個進程)"
    UPTIME=$(ssh $NODE "ps -p \$(ps aux | grep 'train_mem.py' | grep 'local_rank=0' | grep -v grep | awk '{print \$2}') -o etime= | tr -d ' '")
    echo "  ⏱️  運行時間: $UPTIME"
else
    echo "  ❌ 訓練進程未運行"
fi
echo ""

# 3. 檢查 checkpoint 保存狀態
echo "💾 Checkpoint 保存狀態:"
CHECKPOINT_COUNT=$(ssh $NODE "find $OUTPUT_DIR -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | wc -l")
if [ $CHECKPOINT_COUNT -gt 0 ]; then
    echo "  ✅ 已保存 $CHECKPOINT_COUNT 個 checkpoint:"
    ssh $NODE "ls -lth $OUTPUT_DIR | grep checkpoint | head -5" | awk '{print "    - " $9 " (" $5 ", " $6 " " $7 " " $8 ")"}'
else
    echo "  ⏳ 尚未到達保存點 (save_steps=5000)"
fi
echo ""

# 4. 檢查 TensorBoard 日誌
echo "📈 TensorBoard 日誌:"
TB_DIR="$OUTPUT_DIR/runs"
TB_LOG=$(ssh $NODE "find $TB_DIR -name 'events.out.tfevents.*' 2>/dev/null | head -1")
if [ -n "$TB_LOG" ]; then
    TB_SIZE=$(ssh $NODE "ls -lh $TB_LOG" | awk '{print $5}')
    TB_TIME=$(ssh $NODE "ls -lh $TB_LOG" | awk '{print $6 " " $7 " " $8}')
    echo "  ✅ 日誌文件: $TB_SIZE (更新於 $TB_TIME)"
else
    echo "  ❌ 未找到 TensorBoard 日誌"
fi
echo ""

# 5. 讀取最新的訓練指標（從容器內的日誌）
echo "📉 最新訓練指標 (最近 5 步):"
if ssh $NODE "test -f /tmp/finetune_output.log"; then
    ssh $NODE "tail -100 /tmp/finetune_output.log 2>/dev/null | grep -E \"'loss':|'learning_rate':\" | tail -5" || \
    echo "  ℹ️  暫無日誌數據（訓練剛開始或日誌未重定向）"
else
    echo "  ℹ️  日誌文件未找到"
    echo "  💡 提示: 在容器內運行訓練時，可以將輸出重定向到文件以便監控"
fi
echo ""

# 6. 估算完成時間
echo "⏰ 訓練進度估算:"
echo "  📝 配置: save_steps=5000, total_steps≈10415 (665k samples / batch_size 64)"
echo "  💾 預計保存 checkpoint: step 5000, step 10000"
echo ""

# 7. 磁盤使用情況
echo "💿 磁盤使用:"
DISK_USAGE=$(ssh $NODE "du -sh $OUTPUT_DIR 2>/dev/null" | awk '{print $1}')
echo "  輸出目錄大小: ${DISK_USAGE:-計算中...}"
echo ""

echo "=========================================="
echo "監控時間: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""
echo "💡 使用方法:"
echo "  - 實時監控: watch -n 30 $0"
echo "  - 查看 GPU: ssh $NODE nvidia-smi"
echo "  - 查看 TensorBoard: tensorboard --logdir=$OUTPUT_DIR/runs"
