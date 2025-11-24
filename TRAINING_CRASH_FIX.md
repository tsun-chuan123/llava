# 訓練 100% 完成後崩潰問題修復

## 🔴 問題描述

訓練跑到 100% 完成後崩潰，導致所有訓練成果丟失，checkpoint 目錄為空。

## 🔍 原因分析

### 根本原因
訓練腳本中的 `save_steps` 設置為 **50,000**，但實際訓練只有 **41,581 步**（1 個 epoch）。

```bash
# 原始設置（有問題）
--save_strategy "steps"
--save_steps 50000        # ❌ 永遠不會觸發保存！
--save_total_limit 1
```

### 計算說明
- 數據集大小: 665,298 個樣本
- Batch size: 2
- Gradient accumulation: 8
- Effective batch size: 2 × 8 = 16
- 每個 epoch 的步數: 665,298 ÷ 16 = **41,581 步**
- Epochs: 1

**結果**: 訓練完成前從未達到 50,000 步，所以沒有保存任何 checkpoint！

## ✅ 解決方案

### 修改 1: 改用 epoch 策略
```bash
--save_strategy "epoch"   # ✅ 每個 epoch 結束時保存
--save_steps 5000         # ✅ 同時每 5000 步保存一次（雙重保險）
--save_total_limit 2      # ✅ 保留最近 2 個 checkpoint
```

### 修改 2: 添加訓練狀態檢查
訓練腳本結束後會自動檢查：
- 訓練是否成功完成
- Checkpoint 是否正確保存
- 提供詳細的診斷信息

## 📊 修改對比

| 項目 | 原始設置 | 修復後設置 | 說明 |
|------|---------|-----------|------|
| `save_strategy` | `"steps"` | `"epoch"` | 確保訓練結束時保存 |
| `save_steps` | `50000` | `5000` | 定期保存（每 5000 步） |
| `save_total_limit` | `1` | `2` | 保留 2 個 checkpoint 以防萬一 |

## 🚀 如何重新開始訓練

### 方法 1: 直接重新訓練（推薦）
```bash
bash scripts/v1_5/finetune_gptoss_lora.sh
```

### 方法 2: 檢查當前狀態後再訓練
```bash
# 1. 檢查訓練狀態
bash scripts/check_training_status.sh

# 2. 重新開始訓練
bash scripts/v1_5/finetune_gptoss_lora.sh
```

## 📁 預期結果

訓練完成後，你應該會看到以下檔案：

```
./checkpoints/llava-gptoss-20b-finetune-lora/
├── adapter_config.json          # LoRA 配置
├── adapter_model.bin            # LoRA 權重（PyTorch 格式）
├── adapter_model.safetensors    # LoRA 權重（SafeTensors 格式）
├── config.json                  # 模型配置
├── tokenizer_config.json        # Tokenizer 配置
├── special_tokens_map.json      # 特殊 token 映射
└── ...其他配置檔案
```

## 💡 額外建議

### 1. 監控訓練進度
```bash
# 實時查看訓練日誌
tail -f wandb/latest-run/files/output.log
```

### 2. 檢查 GPU 記憶體使用
```bash
watch -n 1 nvidia-smi
```

### 3. 保存策略建議

根據不同的訓練時長，建議的 `save_steps` 設置：

| 總步數 | 推薦 save_steps | 說明 |
|--------|----------------|------|
| < 10,000 | `epoch` only | 小數據集，只在結束時保存 |
| 10,000 - 50,000 | `2000 - 5000` | 中等數據集，定期保存 |
| > 50,000 | `5000 - 10000` | 大數據集，避免過於頻繁保存 |

你的情況是 41,581 步，所以 `5000` 是合適的選擇。

## 🔧 其他改進

腳本現在還包含：
- ✅ 訓練退出碼檢查
- ✅ Checkpoint 存在性驗證
- ✅ 詳細的保存檔案列表
- ✅ 友好的錯誤提示

## 📞 如果還有問題

如果重新訓練後仍然遇到問題，請檢查：

1. **磁碟空間**: `df -h`
2. **權限問題**: `ls -la checkpoints/`
3. **DeepSpeed 錯誤**: 查看 `wandb/latest-run/logs/debug.log`
4. **記憶體不足**: 降低 batch size 或 gradient accumulation

---

**修改時間**: 2025-11-24  
**影響的檔案**: 
- `scripts/v1_5/finetune_gptoss_lora.sh` (已修復)
- `scripts/check_training_status.sh` (新增診斷工具)
