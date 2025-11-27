#!/bin/bash
#SBATCH --job-name=llava-pretrain      # 工作名稱
#SBATCH --partition=normal2            # 使用 normal2 分區
#SBATCH --gres=gpu:2                   # 使用 2 張 GPU
#SBATCH --time=6:00:00                 # 時間限制 6 小時
#SBATCH --ntasks=1                     # 任務數
#SBATCH --cpus-per-task=8              # 每任務 CPU 數
#SBATCH --mem=64G                      # 記憶體
#SBATCH --output=logs/pretrain_%j.out  # 輸出日誌
#SBATCH --error=logs/pretrain_%j.err   # 錯誤日誌

# 創建日誌目錄
mkdir -p logs

# 顯示工作資訊
echo "=========================================="
echo "SLURM Job Information"
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start Time: $(date)"
echo "Working Directory: $(pwd)"
echo "=========================================="
echo ""

# 設置環境變數
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONPATH="${PYTHONPATH}:${SLURM_SUBMIT_DIR}"
export HF_HOME="${HOME}/.cache/huggingface"
export TRANSFORMERS_CACHE="${HOME}/.cache/huggingface/transformers"
export HF_DATASETS_CACHE="${HOME}/.cache/huggingface/datasets"

# 進入工作目錄
cd ${SLURM_SUBMIT_DIR}

# 模型參數
MODEL_VERSION="gptoss-v1"
BASE_MODEL="openai/gpt-oss-20b"
VISION_TOWER="openai/clip-vit-large-patch14"

# 訓練參數 (2 GPU 優化)
BATCH_SIZE=4           # 每 GPU batch size
GRAD_ACCUM=4           # 總有效 batch = 2*4*4 = 32
LEARNING_RATE=1e-3     # Projector only 用較高 LR
EPOCHS=1

# 路徑設置
DATA_PATH="./playground/data/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json"
IMAGE_FOLDER="./playground/data/LLaVA-Pretrain"
OUTPUT_DIR="./checkpoints/llava-gptoss-20b-pretrain"

# 創建輸出目錄
mkdir -p ${OUTPUT_DIR}

echo "=========================================="
echo "GPT-OSS + LLaVA Pretrain"
echo "=========================================="
echo "Model: ${BASE_MODEL}"
echo "Vision: ${VISION_TOWER}"
echo "Hidden: 1024 → 2880"
echo "Projector: conv (spatial-preserving)"
echo "GPUs: 2"
echo "Batch: ${BATCH_SIZE} x ${GRAD_ACCUM} x 2 = $((BATCH_SIZE * GRAD_ACCUM * 2))"
echo "LR: ${LEARNING_RATE}"
echo "=========================================="
echo ""

# 使用 Singularity 執行訓練
singularity exec --nv ~/gptoss.sif bash -c "
    cd ${SLURM_SUBMIT_DIR}
    export PYTHONPATH=\"\${PYTHONPATH}:${SLURM_SUBMIT_DIR}\"
    export HF_HOME=\"${HOME}/.cache/huggingface\"
    export TRANSFORMERS_CACHE=\"${HOME}/.cache/huggingface/transformers\"
    export HF_DATASETS_CACHE=\"${HOME}/.cache/huggingface/datasets\"
    mkdir -p \${HF_HOME} \${TRANSFORMERS_CACHE} \${HF_DATASETS_CACHE}
    
    deepspeed --num_gpus=2 llava/train/train_mem.py \
        --deepspeed ./scripts/zero2.json \
        --model_name_or_path ${BASE_MODEL} \
        --version plain \
        --data_path ${DATA_PATH} \
        --image_folder ${IMAGE_FOLDER} \
        --vision_tower ${VISION_TOWER} \
        --mm_projector_type conv \
        --tune_mm_mlp_adapter True \
        --mm_vision_select_layer -2 \
        --mm_use_im_start_end False \
        --mm_use_im_patch_token False \
        --bf16 True \
        --output_dir ${OUTPUT_DIR} \
        --num_train_epochs ${EPOCHS} \
        --per_device_train_batch_size ${BATCH_SIZE} \
        --per_device_eval_batch_size 2 \
        --gradient_accumulation_steps ${GRAD_ACCUM} \
        --save_strategy steps \
        --save_steps 2000 \
        --save_total_limit 2 \
        --learning_rate ${LEARNING_RATE} \
        --weight_decay 0. \
        --warmup_ratio 0.03 \
        --lr_scheduler_type cosine \
        --logging_steps 10 \
        --tf32 True \
        --model_max_length 2048 \
        --gradient_checkpointing True \
        --dataloader_num_workers 4 \
        --lazy_preprocess True \
        --report_to tensorboard
"

echo ""
echo "=========================================="
echo "Training Completed!"
echo "End Time: $(date)"
echo "Output: ${OUTPUT_DIR}"
echo "=========================================="
