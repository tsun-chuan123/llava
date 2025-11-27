# SLURM 批次作業使用說明

## 📋 腳本說明

我為你創建了三個 sbatch 腳本來在 SLURM 集群上執行訓練：

### 1️⃣ 預訓練腳本 (第一階段)
**檔案**: `scripts/v1_5/sbatch_pretrain_gptoss.sh`
- 只訓練 vision projector (1024→2880)
- 預計時間: ~2-4 小時
- GPU: 2 張
- 輸出: `./checkpoints/llava-gptoss-20b-pretrain/mm_projector.bin`

### 2️⃣ 微調腳本 (第二階段)
**檔案**: `scripts/v1_5/sbatch_finetune_gptoss.sh`
- 訓練完整模型 (LLM + projector)
- 預計時間: ~8-12 小時
- GPU: 2 張
- **需要**: 第一階段的 mm_projector.bin

### 3️⃣ 完整流程腳本
**檔案**: `scripts/v1_5/sbatch_full_pipeline.sh`
- 自動執行預訓練 + 微調
- 預計時間: ~12-16 小時
- GPU: 2 張

---

## 🚀 使用方法

### 方式 A: 分階段執行 (推薦)

```bash
# 1. 提交預訓練作業
cd /home/u3679051/llava
sbatch scripts/v1_5/sbatch_pretrain_gptoss.sh

# 2. 查看作業狀態
squeue -u u3679051

# 3. 查看日誌 (即時)
tail -f logs/pretrain_<JOB_ID>.out

# 4. 等預訓練完成後，提交微調作業
sbatch scripts/v1_5/sbatch_finetune_gptoss.sh
```

### 方式 B: 一次執行完整流程

```bash
cd /home/u3679051/llava
sbatch scripts/v1_5/sbatch_full_pipeline.sh
```

---

## 📊 監控作業

```bash
# 查看所有作業
squeue -u u3679051

# 查看作業詳情
scontrol show job <JOB_ID>

# 即時查看輸出
tail -f logs/pretrain_<JOB_ID>.out
tail -f logs/finetune_<JOB_ID>.out

# 取消作業
scancel <JOB_ID>
```

---

## 📁 日誌位置

所有日誌會保存在 `logs/` 目錄：
- `logs/pretrain_<JOB_ID>.out` - 預訓練標準輸出
- `logs/pretrain_<JOB_ID>.err` - 預訓練錯誤輸出
- `logs/finetune_<JOB_ID>.out` - 微調標準輸出
- `logs/finetune_<JOB_ID>.err` - 微調錯誤輸出
- `logs/full_pipeline_<JOB_ID>.out` - 完整流程輸出

---

## ✅ 檢查點位置

訓練完成後，模型會保存在：
- **預訓練**: `./checkpoints/llava-gptoss-20b-pretrain/`
- **微調**: `./checkpoints/llava-gptoss-20b-finetune/`

---

## 🔧 自訂設定

### 調整 GPU 數量
編輯 sbatch 腳本中的：
```bash
#SBATCH --gres=gpu:2    # 改成你需要的 GPU 數量
```

### 調整時間限制
```bash
#SBATCH --time=6:00:00  # 格式: 小時:分鐘:秒
```

### 調整 CPU 核心數
```bash
#SBATCH --cpus-per-task=8  # 每個任務的 CPU 數
```

---

## 🆚 與 salloc 的差異

| 特性 | salloc (互動式) | sbatch (批次) |
|------|----------------|--------------|
| 使用方式 | 手動執行命令 | 自動執行腳本 |
| 需要連線 | 需要保持連線 | 可以登出 |
| 適用場景 | 測試、除錯 | 長時間訓練 |
| 資源管理 | 手動管理 | 自動管理 |

---

## ⚠️ 注意事項

1. **確保資料存在**:
   - `./playground/data/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json`
   - `./playground/data/llava_v1_5_mix665k.json`

2. **檢查磁碟空間**:
   ```bash
   df -h /home/u3679051
   ```

3. **預訓練必須先完成**:
   - 微調腳本會檢查 `mm_projector.bin` 是否存在
   - 如果不存在會自動終止

4. **作業優先級**:
   - 根據集群使用情況，作業可能需要排隊
   - 使用 `squeue` 查看排隊狀態

---

## 🐛 常見問題

### Q: 作業一直在 PENDING 狀態？
A: 資源不足，正在排隊。使用 `squeue` 查看隊列。

### Q: 作業失敗了怎麼辦？
A: 檢查 `logs/*.err` 檔案查看錯誤訊息。

### Q: 如何重新開始訓練？
A: 刪除對應的 checkpoint 目錄，重新提交作業。

### Q: 可以在作業執行中途查看進度嗎？
A: 可以！使用 `tail -f logs/<作業名稱>_<JOB_ID>.out`

---

## 📞 需要幫助？

如果遇到問題，檢查：
1. SLURM 日誌: `logs/*.err`
2. 訓練日誌: `logs/*.out`
3. TensorBoard: `tensorboard --logdir=./checkpoints/`
