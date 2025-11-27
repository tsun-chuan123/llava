#!/bin/bash
# 在 Singularity 容器內執行此腳本來設定環境

# 設定 HuggingFace 快取目錄（避免寫入唯讀檔案系統）
export HF_HOME="${HOME}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HOME}/.cache/huggingface/transformers"
export HF_DATASETS_CACHE="${HOME}/.cache/huggingface/datasets"
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 禁用 wandb（避免 SSL 證書問題）
export WANDB_DISABLED=true

# 創建必要目錄
mkdir -p ${HF_HOME} ${TRANSFORMERS_CACHE} ${HF_DATASETS_CACHE}

echo "=========================================="
echo "環境變數已設定："
echo "=========================================="
echo "HF_HOME: ${HF_HOME}"
echo "TRANSFORMERS_CACHE: ${TRANSFORMERS_CACHE}"
echo "HF_DATASETS_CACHE: ${HF_DATASETS_CACHE}"
echo "PYTHONPATH: ${PYTHONPATH}"
echo "WANDB_DISABLED: ${WANDB_DISABLED}"
echo "=========================================="
echo ""
echo "現在可以執行訓練腳本了！"
echo "範例: bash scripts/v1_5/pretrain_gptoss.sh"
echo ""
