#!/bin/bash

# GPT-OSS Vision Model Finetuning Script
# 第二階段:全模型微調

# 設置環境變數
export CUDA_VISIBLE_DEVICES=0,1,2,3  # 使用 4 張 H100
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export HF_HOME="/work/u3679051/.cache/huggingface"
export TRANSFORMERS_CACHE="/work/u3679051/.cache/huggingface/transformers"
export HF_DATASETS_CACHE="/work/u3679051/.cache/huggingface/datasets"

# 模型參數
BASE_MODEL="openai/gpt-oss-20b"
# 使用完整的 pretrain checkpoint (包含 config.json)
PRETRAIN_CHECKPOINT="./checkpoints/llava-gptoss-20b-pretrain/llava-gptoss-20b-pretrain"
VISION_TOWER="openai/clip-vit-large-patch14"

# 從已有的 checkpoint 繼續訓練（如果存在）
RESUME_CHECKPOINT="./checkpoints/llava-gptoss-20b-finetune/checkpoint-5000"

# 訓練參數 (針對 4x H100 80GB 優化)
BATCH_SIZE=4          # 每張卡 4 個樣本 (H100 80GB 很夠用)
GRAD_ACCUM=4          # 總 batch = 4 GPUs x 4 batch x 4 accum = 64
LEARNING_RATE=2e-5
EPOCHS=1

# 路徑設置
DATA_PATH="/work/u3679051/llava_data/llava_v1_5_mix665k.json"
IMAGE_FOLDER="/work/u3679051/llava_data"
OUTPUT_DIR="./checkpoints/llava-gptoss-20b-finetune"

# 創建輸出目錄
mkdir -p ${OUTPUT_DIR}

echo "=========================================="
echo "GPT-OSS + LLaVA Finetune"
echo "=========================================="
echo "Base Model: ${BASE_MODEL}"
echo "Pretrain Checkpoint: ${PRETRAIN_CHECKPOINT}"
echo "Vision: ${VISION_TOWER}"
echo "Data: ${DATA_PATH}"
echo "Batch: ${BATCH_SIZE} x ${GRAD_ACCUM} = $((BATCH_SIZE * GRAD_ACCUM))"
echo "LR: ${LEARNING_RATE}"
echo "=========================================="
echo ""

# 檢查是否從已有 checkpoint 繼續訓練
if [ -d "${RESUME_CHECKPOINT}" ]; then
    echo "✓ 發現已有 checkpoint，將從 ${RESUME_CHECKPOINT} 繼續訓練"
    RESUME_FLAG="--resume_from_checkpoint ${RESUME_CHECKPOINT}"
else
    echo "⚠ 未發現已有 checkpoint，將從頭開始訓練"
    # 檢查 pretrain checkpoint
    if [ ! -f "${PRETRAIN_CHECKPOINT}/mm_projector.bin" ]; then
        echo "❌ 錯誤: 找不到 pretrain checkpoint: ${PRETRAIN_CHECKPOINT}/mm_projector.bin"
        echo "請先運行 pretrain_gptoss.sh"
        exit 1
    fi
    RESUME_FLAG=""
fi

# 檢查數據文件
if [ ! -f "${DATA_PATH}" ]; then
    echo "❌ 錯誤: 找不到數據文件: ${DATA_PATH}"
    exit 1
fi

echo "✓ 檢查通過，開始訓練..."
echo ""

# 第二階段：全模型微調
deepspeed llava/train/train_mem.py \
    --deepspeed ./scripts/zero3.json \
    --model_name_or_path ${BASE_MODEL} \
    --version v1 \
    --data_path ${DATA_PATH} \
    --image_folder ${IMAGE_FOLDER} \
    --vision_tower ${VISION_TOWER} \
    --pretrain_mm_mlp_adapter ${PRETRAIN_CHECKPOINT}/mm_projector.bin \
    --mm_projector_type conv \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ${OUTPUT_DIR} \
    --num_train_epochs ${EPOCHS} \
    --per_device_train_batch_size ${BATCH_SIZE} \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --save_strategy "steps" \
    --save_steps 5000 \
    --save_total_limit 1 \
    --learning_rate ${LEARNING_RATE} \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to tensorboard \
    --ddp_find_unused_parameters False \
    ${RESUME_FLAG}

echo ""
echo "=========================================="
echo "微調完成！最終模型保存在: ${OUTPUT_DIR}"
echo "=========================================="
