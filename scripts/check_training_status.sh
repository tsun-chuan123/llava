#!/bin/bash

# 訓練狀態檢查腳本
echo "=========================================="
echo "LLaVA GPT-OSS 訓練狀態檢查"
echo "=========================================="
echo ""

# 檢查最近的 wandb run
LATEST_RUN=$(readlink -f wandb/latest-run)
if [ -d "$LATEST_RUN" ]; then
    echo "📊 最近的訓練運行: $(basename $LATEST_RUN)"
    echo ""
    
    # 檢查訓練是否完成
    if [ -f "$LATEST_RUN/files/output.log" ]; then
        TOTAL_STEPS=$(grep -oP "{'loss'.*'epoch': [0-9.]+}" "$LATEST_RUN/files/output.log" | wc -l)
        LAST_EPOCH=$(grep -oP "'epoch': \K[0-9.]+" "$LATEST_RUN/files/output.log" | tail -1)
        LAST_LOSS=$(grep -oP "'loss': \K[0-9.]+" "$LATEST_RUN/files/output.log" | tail -1)
        
        echo "📈 訓練統計:"
        echo "   總步數: $TOTAL_STEPS"
        echo "   最後 epoch: $LAST_EPOCH"
        echo "   最後 loss: $LAST_LOSS"
        echo ""
    fi
fi

# 檢查 checkpoint 目錄
echo "📁 Checkpoint 目錄狀態:"
echo ""

for checkpoint_dir in ./checkpoints/llava-gptoss-20b-*; do
    if [ -d "$checkpoint_dir" ]; then
        dir_name=$(basename "$checkpoint_dir")
        file_count=$(find "$checkpoint_dir" -type f | wc -l)
        dir_size=$(du -sh "$checkpoint_dir" 2>/dev/null | cut -f1)
        
        echo "   📂 $dir_name"
        echo "      檔案數: $file_count"
        echo "      大小: $dir_size"
        
        # 列出重要檔案
        if [ $file_count -gt 0 ]; then
            echo "      重要檔案:"
            ls -1 "$checkpoint_dir" | grep -E "config\.json|adapter_config\.json|adapter_model\.bin|adapter_model\.safetensors|mm_projector\.bin|pytorch_model\.bin" | sed 's/^/         - /'
        else
            echo "      ⚠️  目錄為空！"
        fi
        echo ""
    fi
done

# 提供建議
echo "=========================================="
echo "💡 建議："
echo "=========================================="

if [ ! -d "./checkpoints/llava-gptoss-20b-finetune-lora" ] || [ -z "$(ls -A ./checkpoints/llava-gptoss-20b-finetune-lora 2>/dev/null)" ]; then
    echo ""
    echo "❌ 問題: LoRA 微調目錄為空或不存在"
    echo ""
    echo "🔧 原因分析:"
    echo "   1. save_steps (50000) 大於總訓練步數 (~41581)"
    echo "   2. 訓練完成時沒有觸發保存"
    echo ""
    echo "✅ 解決方案已應用:"
    echo "   1. 修改 save_strategy 為 'epoch' - 確保訓練結束時保存"
    echo "   2. 降低 save_steps 為 5000 - 定期保存 checkpoint"
    echo "   3. 增加 save_total_limit 為 2 - 保留最近 2 個 checkpoint"
    echo ""
    echo "🚀 下一步:"
    echo "   重新運行訓練腳本："
    echo "   bash scripts/v1_5/finetune_gptoss_lora.sh"
    echo ""
else
    echo "✅ LoRA checkpoint 存在且包含檔案"
fi

echo "=========================================="
