#!/bin/bash
#SBATCH --job-name=llava-finetune      # 作業名稱
#SBATCH --account=ACD114147            # 帳號
#SBATCH --partition=normal             # 分區 (H100)
#SBATCH --gres=gpu:4                   # 請求 4 張 H100 GPU
#SBATCH --time=48:00:00                # 時間限制 48 小時
#SBATCH --nodes=1                      # 使用 1 個節點
#SBATCH --ntasks=1                     # 1 個任務
#SBATCH --cpus-per-task=32             # 每個任務 32 個 CPU
#SBATCH --mem=320G                     # 記憶體 320GB
#SBATCH --output=logs/finetune_%j.out  # 標準輸出 (%j 會被替換為 job ID)
#SBATCH --error=logs/finetune_%j.err   # 標準錯誤

# 創建日誌目錄
mkdir -p logs

echo "=========================================="
echo "SLURM Job Information"
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Job Name: ${SLURM_JOB_NAME}"
echo "Node: ${SLURM_NODELIST}"
echo "Start Time: $(date)"
echo "=========================================="
echo ""

# 進入專案目錄
cd /home/u3679051/llava

# 模型參數
BASE_MODEL="openai/gpt-oss-20b"
PRETRAIN_CHECKPOINT="./checkpoints/llava-gptoss-20b-pretrain/llava-gptoss-20b-pretrain"
VISION_TOWER="openai/clip-vit-large-patch14"
RESUME_CHECKPOINT="./checkpoints/llava-gptoss-20b-finetune/checkpoint-5000"

# 訓練參數
BATCH_SIZE=4
GRAD_ACCUM=4
LEARNING_RATE=2e-5
EPOCHS=1

# 路徑設置
DATA_PATH="/work/u3679051/llava_data/llava_v1_5_mix665k.json"
IMAGE_FOLDER="/work/u3679051/llava_data"
OUTPUT_DIR="./checkpoints/llava-gptoss-20b-finetune"

# 創建輸出目錄
mkdir -p ${OUTPUT_DIR}

# 檢查預訓練模型是否存在
if [ ! -f "${PRETRAIN_CHECKPOINT}/mm_projector.bin" ]; then
    echo "❌ 錯誤：找不到預訓練的 mm_projector.bin"
    echo "請先執行: sbatch scripts/v1_5/sbatch_pretrain_gptoss.sh"
    exit 1
fi

# 檢查是否從已有 checkpoint 繼續訓練
if [ -d "${RESUME_CHECKPOINT}" ]; then
    echo "✓ 發現已有 checkpoint，將從 ${RESUME_CHECKPOINT} 繼續訓練"
    RESUME_FLAG="--resume_from_checkpoint ${RESUME_CHECKPOINT}"
else
    echo "⚠ 未發現已有 checkpoint，將從頭開始訓練"
    RESUME_FLAG=""
fi

# 檢查數據文件
if [ ! -f "${DATA_PATH}" ]; then
    echo "❌ 錯誤: 找不到數據文件: ${DATA_PATH}"
    exit 1
fi

echo "=========================================="
echo "GPT-OSS + LLaVA Finetune Configuration"
echo "=========================================="
echo "Base Model: ${BASE_MODEL}"
echo "Pretrain Checkpoint: ${PRETRAIN_CHECKPOINT}"
echo "Vision: ${VISION_TOWER}"
echo "Data: ${DATA_PATH}"
echo "Batch: ${BATCH_SIZE} x ${GRAD_ACCUM} = $((BATCH_SIZE * GRAD_ACCUM))"
echo "LR: ${LEARNING_RATE}"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
echo ""
echo "✓ 檢查通過，開始訓練..."
echo ""

# 在 Singularity 容器中執行訓練
# 注意：-B 綁定路徑，--nv 啟用 GPU 支持
singularity exec --nv \
    -B /work:/work \
    -B $HOME:$HOME \
    ~/gptoss.sif bash -c "
    cd /home/u3679051/llava && \
    export CUDA_VISIBLE_DEVICES=0,1,2,3 && \
    export PYTHONPATH=\"\${PYTHONPATH}:\$(pwd)\" && \
    export HF_HOME=\"/work/u3679051/.cache/huggingface\" && \
    export TRANSFORMERS_CACHE=\"/work/u3679051/.cache/huggingface/transformers\" && \
    export HF_DATASETS_CACHE=\"/work/u3679051/.cache/huggingface/datasets\" && \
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
        --save_strategy steps \
        --save_steps 5000 \
        --save_total_limit 1 \
        --learning_rate ${LEARNING_RATE} \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --logging_steps 1 \
        --tf32 True \
        --model_max_length 2048 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --lazy_preprocess True \
        --report_to tensorboard \
        --ddp_find_unused_parameters False \
        ${RESUME_FLAG}
"

echo ""
echo "=========================================="
echo "Job Completed"
echo "End Time: $(date)"
echo "=========================================="
