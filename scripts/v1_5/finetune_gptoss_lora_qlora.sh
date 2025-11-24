#!/bin/bash

# GPT-OSS Vision Model QLoRA Finetuning Script
# 使用 4-bit 量化 + LoRA 進行參數高效微調
# 這個配置可以避免 requires_grad 問題

################## 模型設定 ##################
PROMPT_VERSION=v1
BASE_MODEL="openai/gpt-oss-20b"
VISION_TOWER="openai/clip-vit-large-patch14"
##########################################

# 預訓練的 MM Projector
PRETRAIN_CHECKPOINT="./checkpoints/llava-gptoss-20b-pretrain"

# 訓練資料集路徑
DATA_PATH="./playground/data/llava_v1_5_mix665k.json"
IMAGE_FOLDER="./playground/data"

# 輸出目錄
OUTPUT_DIR="./checkpoints/llava-gptoss-20b-finetune-qlora"

# 檢查資料集是否存在
if [ ! -f "$DATA_PATH" ]; then
    echo "錯誤: 找不到資料集檔案 $DATA_PATH"
    exit 1
fi

if [ ! -d "$IMAGE_FOLDER" ]; then
    echo "錯誤: 找不到圖片資料夾 $IMAGE_FOLDER"
    exit 1
fi

# 檢查預訓練的 MM Projector
if [ ! -f "$PRETRAIN_CHECKPOINT/mm_projector.bin" ]; then
    echo "錯誤: 找不到預訓練的 MM Projector: $PRETRAIN_CHECKPOINT/mm_projector.bin"
    echo "請先執行 pretrain 階段"
    exit 1
fi

echo "=================================="
echo "開始 GPT-OSS QLoRA 微調..."
echo "=================================="
echo "基礎模型: $BASE_MODEL"
echo "預訓練 Projector: $PRETRAIN_CHECKPOINT/mm_projector.bin"
echo "資料集: $DATA_PATH"
echo "輸出: $OUTPUT_DIR"
echo "配置: QLoRA (4-bit), ZeRO-2, LoRA rank=128"
echo "=================================="

# 使用 QLoRA (4-bit quantization) + LoRA
# 這個配置可以避免 tune_mm_mlp_adapter 導致的 requires_grad 問題
deepspeed llava/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --lora_enable True \
    --lora_r 128 \
    --lora_alpha 256 \
    --lora_dropout 0.05 \
    --bits 4 \
    --model_name_or_path ${BASE_MODEL} \
    --version ${PROMPT_VERSION} \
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
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 50000 \
    --save_total_limit 1 \
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --lazy_preprocess True \
    --report_to wandb

echo ""
echo "=================================="
echo "QLoRA 微調完成!"
echo "=================================="
echo "LoRA 權重保存在: ${OUTPUT_DIR}"
echo ""
echo "使用以下命令合併 LoRA 權重:"
echo "python scripts/merge_lora_weights.py \\"
echo "    --model-path ${OUTPUT_DIR} \\"
echo "    --model-base ${BASE_MODEL} \\"
echo "    --save-model-path ./checkpoints/llava-gptoss-20b-finetune-merged"
echo "=================================="
