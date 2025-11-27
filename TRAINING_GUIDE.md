# LLaVA GPT-OSS 訓練指南

## 環境狀態檢查

您的 SLURM 集群狀況：
- **可用分區**: normal2 (最適合)
- **時間限制**: 2 天
- **可用節點**: hgpn[39-46]
- **Singularity 映像**: ~/gptoss.sif (11GB)

---

## 🎯 快速開始

### 方法 1: 使用 sbatch (推薦用於長時間訓練)

```bash
# 1. 檢查數據是否存在
ls -lh playground/data/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json

# 2. 提交訓練工作
cd /home/u3679051/llava
sbatch scripts/v1_5/pretrain_gptoss_sbatch.sh

# 3. 查看工作狀態
squeue -u u3679051

# 4. 查看日誌（即時）
tail -f logs/pretrain_<JOB_ID>.out
```

### 方法 2: 使用 salloc + singularity (互動式測試)

```bash
# 1. 申請資源
salloc -p normal2 --gres=gpu:2 --time=6:00:00

# 2. 等待分配節點後，進入 Singularity
singularity shell --nv ~/gptoss.sif

# 3. 在容器內執行（需要手動設定）
Singularity> cd /home/u3679051/llava
Singularity> export PYTHONPATH="${PYTHONPATH}:$(pwd)"
Singularity> bash scripts/v1_5/pretrain_gptoss.sh
```

### 方法 3: 使用預設的互動式腳本

```bash
# 一鍵進入互動式環境
sbatch scripts/v1_5/interactive_shell.sh

# 查看分配的節點
squeue -u u3679051

# SSH 到分配的節點
ssh hgpn<NODE_NUMBER>
```

---

## 📝 訓練腳本說明

### pretrain_gptoss_sbatch.sh 的特點：

✅ **SLURM 整合**
- 自動管理 GPU 資源
- 日誌自動保存到 `logs/` 目錄
- 支援背景執行

✅ **雙 GPU 優化**
- 每 GPU batch size = 4
- Gradient accumulation = 4
- 總有效 batch = 32

✅ **容器化執行**
- 使用 Singularity 確保環境一致
- 自動掛載 GPU

⚠️ **與原腳本的差異**
- `CUDA_VISIBLE_DEVICES=0,1` (雙 GPU)
- `--num_gpus=2` (DeepSpeed 設定)
- 移除 wandb，改用 tensorboard
- 調整 save_steps 為 2000

---

## 🔍 檢查訓練進度

### 查看工作狀態
```bash
# 查看所有工作
squeue -u u3679051

# 詳細資訊
scontrol show job <JOB_ID>
```

### 查看日誌
```bash
# 即時查看輸出
tail -f logs/pretrain_<JOB_ID>.out

# 查看錯誤
tail -f logs/pretrain_<JOB_ID>.err

# 查看 TensorBoard
tensorboard --logdir=./checkpoints/llava-gptoss-20b-pretrain
```

### 檢查檢查點
```bash
ls -lh checkpoints/llava-gptoss-20b-pretrain/
```

---

## ⚠️ 常見問題

### 1. 數據不存在
```bash
# 下載預訓練數據
bash scripts/v1_5/download_pretrain_data.sh
```

### 2. OOM (Out of Memory)
修改 `pretrain_gptoss_sbatch.sh`：
```bash
BATCH_SIZE=2           # 降低 batch size
GRAD_ACCUM=8           # 增加 gradient accumulation
```

### 3. 檢查 Singularity 映像
```bash
singularity exec ~/gptoss.sif python --version
singularity exec ~/gptoss.sif which deepspeed
```

### 4. 取消工作
```bash
scancel <JOB_ID>
```

---

## 📊 訓練監控

### GPU 使用率（在節點上執行）
```bash
watch -n 1 nvidia-smi
```

### 磁碟空間
```bash
df -h ~
du -sh checkpoints/
```

---

## 🚀 下一步

訓練完成後：

1. **驗證檢查點**
```bash
ls -lh checkpoints/llava-gptoss-20b-pretrain/checkpoint-*/
```

2. **測試模型**
```bash
python -m llava.serve.cli \
    --model-path checkpoints/llava-gptoss-20b-pretrain \
    --image-file <test_image.jpg>
```

3. **微調**
```bash
bash scripts/v1_5/finetune_gptoss.sh
```

---

## 💡 建議

1. **首次測試**: 使用互動式 salloc，確認環境正確
2. **正式訓練**: 使用 sbatch，可以登出不影響訓練
3. **監控**: 定期檢查日誌和 GPU 使用率
4. **備份**: 重要檢查點要及時備份

祝訓練順利！ 🎉
