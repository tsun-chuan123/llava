#!/bin/bash

# GPT-OSS Vision Model LoRA Finetuning Script
# 第二階段：使用 LoRA 進行參數高效微調

# 設置環境變量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# 模型參數
BASE_MODEL="openai/gpt-oss-20b"
# 使用完整的 pretrain checkpoint (包含 config.json)
PRETRAIN_CHECKPOINT="./checkpoints/llava-gptoss-20b-pretrain"
VISION_TOWER="openai/clip-vit-large-patch14"

# LoRA 訓練參數 (針對 20B 模型 + 32GB VRAM + 30GB RAM 優化)
BATCH_SIZE=2          # LoRA 允許更大的 batch size
GRAD_ACCUM=8          # 降低梯度累積步數
LEARNING_RATE=2e-4    # LoRA 通常使用更大的學習率
EPOCHS=1

# LoRA 參數
LORA_R=128            # LoRA rank (可調整: 64, 128, 256)
LORA_ALPHA=256        # LoRA alpha (通常是 rank 的 2 倍)
LORA_DROPOUT=0.05     # LoRA dropout

# 路徑設置
DATA_PATH="./playground/data/llava_v1_5_mix665k.json"
IMAGE_FOLDER="./playground/data"
OUTPUT_DIR="./checkpoints/llava-gptoss-20b-finetune-lora"

# 第二階段：使用 LoRA 進行全模型微調
# 注意:不再使用 --pretrain_mm_mlp_adapter,因為 LoRA 會重新訓練所有層
# 改為從 pretrain checkpoint 載入完整模型
deepspeed llava/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --lora_enable True \
    --lora_r ${LORA_R} \
    --lora_alpha ${LORA_ALPHA} \
    --lora_dropout ${LORA_DROPOUT} \
    --mm_projector_lr 2e-5 \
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
    --save_strategy "epoch" \
    --save_steps 5000 \
    --save_total_limit 2 \
    --learning_rate ${LEARNING_RATE} \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --lazy_preprocess True \
    --report_to wandb \
    --tune_mm_mlp_adapter False \
    --freeze_mm_mlp_adapter False

# 檢查訓練是否成功
TRAIN_EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "✅ LoRA 微調完成！"
    echo "=========================================="
    
    # 檢查 checkpoint 是否存在
    if [ -d "${OUTPUT_DIR}" ] && [ "$(ls -A ${OUTPUT_DIR})" ]; then
        echo "✅ LoRA 權重已保存在: ${OUTPUT_DIR}"
        echo ""
        echo "📁 已保存的檔案："
        ls -lh ${OUTPUT_DIR}/ | grep -E "adapter|config|bin|safetensors"
        echo ""
        echo "使用以下命令合併 LoRA 權重到基礎模型："
        echo "python scripts/merge_lora_weights.py \\"
        echo "    --model-path ${OUTPUT_DIR} \\"
        echo "    --model-base ${BASE_MODEL} \\"
        echo "    --save-model-path ./checkpoints/llava-gptoss-20b-finetune-merged"
    else
        echo "⚠️  警告：輸出目錄為空或不存在！"
        echo "這可能是因為訓練崩潰或未達到保存點。"
        echo "請檢查 wandb 日誌: wandb/latest-run/files/output.log"
    fi
else
    echo "❌ 訓練失敗，退出碼: ${TRAIN_EXIT_CODE}"
    echo "請檢查錯誤日誌"
fi
echo "=========================================="
