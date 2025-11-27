#!/bin/bash

# 即時監控 Finetune 訓練輸出
# 使用方法: bash scripts/v1_5/monitor_finetune_live.sh [job_id]

# 顏色定義
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

if [ -z "$1" ]; then
    echo -e "${YELLOW}使用方法: $0 <job_id>${NC}"
    echo ""
    echo "當前運行的作業："
    squeue -u $USER -o "%.10i %.12j %.10T %.10M %.6D %R"
    echo ""
    echo -e "${GREEN}請提供 Job ID，或查看最新的日誌：${NC}"
    
    # 找到最新的日誌文件
    LATEST_OUT=$(ls -t logs/finetune_*.out 2>/dev/null | head -n1)
    LATEST_ERR=$(ls -t logs/finetune_*.err 2>/dev/null | head -n1)
    
    if [ -n "$LATEST_OUT" ]; then
        echo -e "${BLUE}最新輸出日誌: $LATEST_OUT${NC}"
        echo "查看方法: tail -f $LATEST_OUT"
    fi
    
    if [ -n "$LATEST_ERR" ]; then
        echo -e "${RED}最新錯誤日誌: $LATEST_ERR${NC}"
        echo "查看方法: tail -f $LATEST_ERR"
    fi
    
    exit 1
fi

JOB_ID=$1
OUT_LOG="logs/finetune_${JOB_ID}.out"
ERR_LOG="logs/finetune_${JOB_ID}.err"

echo "=========================================="
echo "即時監控 LLaVA Finetune 訓練"
echo "=========================================="
echo "Job ID: $JOB_ID"
echo "輸出日誌: $OUT_LOG"
echo "錯誤日誌: $ERR_LOG"
echo "=========================================="
echo ""

# 檢查作業狀態
JOB_STATUS=$(squeue -j $JOB_ID -h -o "%T" 2>/dev/null)

if [ -z "$JOB_STATUS" ]; then
    echo -e "${YELLOW}⚠ 警告: Job $JOB_ID 不在隊列中（可能已完成或不存在）${NC}"
    echo ""
else
    echo -e "${GREEN}✓ Job 狀態: $JOB_STATUS${NC}"
    echo ""
fi

# 檢查日誌文件是否存在
if [ ! -f "$OUT_LOG" ] && [ ! -f "$ERR_LOG" ]; then
    echo -e "${YELLOW}等待日誌文件生成...${NC}"
    echo "（如果作業還在排隊中，日誌文件會在開始運行後生成）"
    echo ""
    
    # 等待日誌文件出現
    while [ ! -f "$OUT_LOG" ] && [ ! -f "$ERR_LOG" ]; do
        sleep 2
        printf "."
    done
    echo ""
    echo -e "${GREEN}✓ 日誌文件已生成${NC}"
    echo ""
fi

# 顯示選項
echo "選擇監控模式："
echo "1. 即時追蹤輸出日誌 (推薦)"
echo "2. 即時追蹤錯誤日誌"
echo "3. 同時顯示輸出和錯誤（分屏）"
echo "4. 查看訓練進度摘要"
echo ""
read -p "請選擇 (1-4): " choice

case $choice in
    1)
        echo -e "${GREEN}開始追蹤輸出日誌...（按 Ctrl+C 退出）${NC}"
        echo ""
        tail -f "$OUT_LOG"
        ;;
    2)
        echo -e "${RED}開始追蹤錯誤日誌...（按 Ctrl+C 退出）${NC}"
        echo ""
        tail -f "$ERR_LOG"
        ;;
    3)
        echo -e "${BLUE}同時顯示輸出和錯誤（需要安裝 multitail）${NC}"
        if command -v multitail &> /dev/null; then
            multitail "$OUT_LOG" "$ERR_LOG"
        else
            echo -e "${YELLOW}multitail 未安裝，使用 tmux 分屏...${NC}"
            echo "請手動執行："
            echo "  tail -f $OUT_LOG"
            echo "  tail -f $ERR_LOG"
        fi
        ;;
    4)
        echo -e "${GREEN}訓練進度摘要：${NC}"
        echo ""
        echo "=== 最近的訓練步驟 ==="
        grep -E "step|loss|epoch" "$OUT_LOG" | tail -n 20
        echo ""
        echo "=== GPU 記憶體使用 ==="
        grep -i "memory" "$OUT_LOG" | tail -n 5
        echo ""
        echo "=== 錯誤信息 ==="
        tail -n 10 "$ERR_LOG"
        ;;
    *)
        echo -e "${RED}無效選擇${NC}"
        exit 1
        ;;
esac
