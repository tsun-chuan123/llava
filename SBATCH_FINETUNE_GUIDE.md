# SBATCH Finetune 使用指南

## 📝 快速開始

### 1️⃣ 提交訓練任務

```bash
cd /home/u3679051/llava
sbatch scripts/v1_5/sbatch_finetune_gptoss.sh
```

提交後會顯示 Job ID，例如：`Submitted batch job 12345`

### 2️⃣ 查看任務狀態

```bash
# 查看所有你的任務
squeue -u $USER

# 查看特定任務的詳細信息
scontrol show job 12345
```

### 3️⃣ 即時監控訓練輸出 ⭐

**方法 1：使用監控腳本（推薦）**
```bash
bash scripts/v1_5/monitor_finetune_live.sh 12345
```

這會給你一個互動式選單：
- 選項 1: 即時追蹤輸出日誌（看訓練進度）
- 選項 2: 即時追蹤錯誤日誌（看是否有錯誤）
- 選項 3: 同時顯示輸出和錯誤
- 選項 4: 查看訓練進度摘要

**方法 2：直接查看日誌文件**
```bash
# 即時追蹤輸出（最常用）
tail -f logs/finetune_12345.out

# 即時追蹤錯誤
tail -f logs/finetune_12345.err

# 查看最後 100 行
tail -n 100 logs/finetune_12345.out
```

**方法 3：搜索特定信息**
```bash
# 查看訓練進度
grep -E "step|loss|epoch" logs/finetune_12345.out | tail -n 20

# 查看 GPU 使用情況
grep -i "memory" logs/finetune_12345.out

# 查看是否有錯誤
grep -i "error" logs/finetune_12345.err
```

### 4️⃣ 取消任務

```bash
scancel 12345
```

### 5️⃣ 查看已完成任務的結果

```bash
# 查看完整輸出
cat logs/finetune_12345.out

# 查看訓練總結
tail -n 50 logs/finetune_12345.out
```

---

## 📊 訓練監控

### 檢查訓練進度
```bash
# 查看當前步數和損失
grep "{'loss':" logs/finetune_12345.out | tail -n 10

# 查看保存的 checkpoint
ls -lh checkpoints/llava-gptoss-20b-finetune/
```

### 使用 TensorBoard 查看訓練曲線
```bash
# 在本地端口啟動 TensorBoard
tensorboard --logdir=checkpoints/llava-gptoss-20b-finetune/runs --port=6006

# 然後在瀏覽器訪問
# http://localhost:6006
```

---

## ⚙️ 常見操作

### 從 checkpoint 繼續訓練
腳本已經自動配置，會檢查是否存在 `checkpoint-5000`，如果存在就自動繼續訓練。

### 修改訓練參數
編輯 `scripts/v1_5/finetune_gptoss.sh`：
```bash
vim scripts/v1_5/finetune_gptoss.sh
```

常見參數：
- `BATCH_SIZE`: 每張卡的批次大小
- `GRAD_ACCUM`: 梯度累積步數
- `LEARNING_RATE`: 學習率
- `EPOCHS`: 訓練輪數

### 查看 checkpoint 空間使用
```bash
du -sh checkpoints/llava-gptoss-20b-finetune/*
```

### 清理舊的日誌
```bash
# 查看日誌大小
du -sh logs/

# 刪除舊日誌（小心使用！）
rm logs/finetune_*.out
rm logs/finetune_*.err
```

---

## 🔍 故障排除

### 任務一直在排隊
```bash
# 查看排隊原因
squeue -u $USER --start

# 查看分區狀態
sinfo -p h100
```

### 任務失敗了
```bash
# 查看錯誤日誌
cat logs/finetune_12345.err

# 查看 SLURM 作業信息
sacct -j 12345 --format=JobID,JobName,State,ExitCode,DerivedExitCode
```

### 磁碟空間不足
```bash
# 檢查空間使用
df -h /home
df -h /work

# 查看各目錄大小
du -sh ~/*
du -sh /work/u3679051/*
```

---

## 📈 訓練完成後

### 檢查最終模型
```bash
ls -lh checkpoints/llava-gptoss-20b-finetune/

# 應該包含：
# - checkpoint-XXXXX/  (最新的 checkpoint)
# - runs/              (TensorBoard 日誌)
```

### 測試模型
```bash
# TODO: 添加模型測試命令
```

---

## 💡 實用技巧

### 1. 後台監控訓練
```bash
# 在 tmux 中運行監控
tmux new -s monitor
bash scripts/v1_5/monitor_finetune_live.sh 12345
# 按 Ctrl+B 然後按 D 離開（訓練會繼續）
# 重新連接: tmux attach -t monitor
```

### 2. 設置訓練完成通知（如果支援）
在 sbatch 腳本最後添加：
```bash
echo "訓練完成！" | mail -s "LLaVA Finetune 完成" your@email.com
```

### 3. 自動備份重要 checkpoint
```bash
# 複製到備份目錄
cp -r checkpoints/llava-gptoss-20b-finetune/checkpoint-XXXXX \
      /work/u3679051/backups/
```

---

## 🎯 完整工作流程範例

```bash
# 1. 提交任務
cd /home/u3679051/llava
sbatch scripts/v1_5/sbatch_finetune_gptoss.sh
# 輸出: Submitted batch job 12345

# 2. 查看狀態
squeue -u $USER

# 3. 開始監控（在新終端或 tmux 中）
bash scripts/v1_5/monitor_finetune_live.sh 12345
# 選擇選項 1 開始即時追蹤

# 4. 訓練中隨時檢查進度
grep "{'loss':" logs/finetune_12345.out | tail -n 5

# 5. 訓練完成後檢查結果
ls -lh checkpoints/llava-gptoss-20b-finetune/
tail -n 100 logs/finetune_12345.out
```

---

**需要幫助？** 查看日誌文件或聯繫管理員。
