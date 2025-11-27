# LLaVA Finetune 模型保存機制檢查報告

## ✅ 檢查時間
2025-11-24 22:25

---

## 📋 檢查項目

### 1. ✅ 訓練腳本配置 (finetune_gptoss.sh)

#### 保存相關參數設置：
```bash
--save_strategy "steps"          # ✅ 按步數保存
--save_steps 5000                 # ✅ 每 5000 步保存一次
--save_total_limit 1              # ✅ 只保留最新的 1 個 checkpoint
--output_dir ./checkpoints/llava-gptoss-20b-finetune  # ✅ 輸出目錄正確
```

**狀態**: ✅ **配置正確**

---

### 2. ✅ DeepSpeed ZeRO-3 配置 (scripts/zero3.json)

#### 關鍵設置：
```json
{
    "zero_optimization": {
        "stage": 3,
        "stage3_gather_16bit_weights_on_model_save": true  // ✅ 保存時收集權重
    }
}
```

**狀態**: ✅ **ZeRO-3 保存配置正確**
- `stage3_gather_16bit_weights_on_model_save: true` 確保在 ZeRO-3 模式下正確保存模型權重

---

### 3. ✅ 訓練代碼保存邏輯 (llava/train/train.py)

#### 保存函數：`safe_save_model_for_hf_trainer()`

```python
def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""
    
    # Pretrain 模式：只保存 mm_projector
    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        # 只保存 Adapter
        keys_to_match = ['mm_projector']
        weight_to_save = get_mm_adapter_state_maybe_zero_3(...)
        torch.save(weight_to_save, ...)
        return
    
    # Finetune 模式：保存完整模型
    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)  # ✅ DeepSpeed 自動處理 ZeRO-3 權重收集
        return
```

**您的訓練模式**: **Finetune 完整模型**
- ✅ 未設置 `tune_mm_mlp_adapter` (預設為 False)
- ✅ 使用 DeepSpeed，會執行 `trainer.save_model(output_dir)`
- ✅ DeepSpeed 會自動處理 ZeRO-3 分片權重的收集和保存

---

### 4. ✅ LLaVATrainer 自定義保存邏輯 (llava/train/llava_trainer.py)

#### `_save_checkpoint()` 方法：

```python
def _save_checkpoint(self, model, trial, metrics=None):
    if getattr(self.args, 'tune_mm_mlp_adapter', False):
        # Pretrain 模式：只保存 adapter
        ...
    else:
        # Finetune 模式：調用父類方法保存完整模型
        super(LLaVATrainer, self)._save_checkpoint(model, trial)  # ✅
```

**狀態**: ✅ **自動調用 Transformers Trainer 的標準保存流程**

---

### 5. ✅ 訓練結束後的最終保存 (llava/train/train.py)

```python
# 訓練完成後
trainer.train()
trainer.save_state()  # ✅ 保存訓練狀態

# 根據模式保存模型
if training_args.lora_enable:
    # LoRA 模式
    ...
else:
    # 完整模型微調模式
    safe_save_model_for_hf_trainer(
        trainer=trainer,
        output_dir=training_args.output_dir  # ✅ 保存到輸出目錄
    )
```

**狀態**: ✅ **訓練結束後會保存最終模型**

---

## 🔍 當前訓練狀態

### GPU 使用情況：
- ✅ 4 張 H200 GPU 正在訓練
- ✅ GPU 利用率: 71%-99%
- ✅ 記憶體使用正常

### 保存進度：
- ⏳ 當前步數: < 5000 (未到第一個保存點)
- 📅 預計保存 checkpoint:
  - **Step 5000**: 訓練約一半時
  - **Step 10000**: 訓練結束時 (約 10415 總步數)
  - **訓練結束**: 最終模型保存到 `./checkpoints/llava-gptoss-20b-finetune/`

---

## 📦 保存的檔案結構

### 中間 Checkpoint (每 5000 步):
```
checkpoints/llava-gptoss-20b-finetune/
├── checkpoint-5000/
│   ├── config.json                          # 模型配置
│   ├── generation_config.json               # 生成配置
│   ├── pytorch_model.bin (或 .safetensors)  # 模型權重
│   ├── trainer_state.json                   # 訓練狀態
│   ├── optimizer.pt (DeepSpeed)             # 優化器狀態
│   └── scheduler.pt                         # 學習率調度器
└── checkpoint-10000/
    └── (同上)
```

### 最終模型 (訓練結束):
```
checkpoints/llava-gptoss-20b-finetune/
├── config.json                    # ✅ 模型配置
├── generation_config.json         # ✅ 生成配置
├── pytorch_model.bin              # ✅ 完整模型權重
├── trainer_state.json             # ✅ 最終訓練狀態
└── runs/                          # ✅ TensorBoard 日誌
    └── Nov24_22-03-33_hgpn39/
```

---

## ✅ 總結

### 模型保存機制檢查結果：**完全正確** ✅

| 檢查項目 | 狀態 | 說明 |
|---------|------|------|
| 保存策略設置 | ✅ | `save_strategy="steps"`, `save_steps=5000` |
| DeepSpeed ZeRO-3 配置 | ✅ | `stage3_gather_16bit_weights_on_model_save=true` |
| 保存函數邏輯 | ✅ | `safe_save_model_for_hf_trainer()` 正確處理 |
| Trainer 自定義方法 | ✅ | `LLaVATrainer._save_checkpoint()` 正確實現 |
| 最終模型保存 | ✅ | 訓練結束後自動保存 |
| 輸出目錄權限 | ✅ | 可寫入，TensorBoard 已在記錄 |
| 訓練模式識別 | ✅ | Finetune 完整模型模式 (非 adapter-only) |

---

## 💡 無需擔心

1. **✅ 保存邏輯完全正確**
   - DeepSpeed ZeRO-3 會自動收集分片權重
   - Transformers Trainer 會正確保存所有組件

2. **✅ 中間 Checkpoint 會自動保存**
   - Step 5000: 第一個 checkpoint
   - Step 10000: 第二個 checkpoint (訓練結束)
   - 由於 `save_total_limit=1`，只保留最新的 checkpoint

3. **✅ 最終模型會保存**
   - 訓練結束後會調用 `safe_save_model_for_hf_trainer()`
   - 保存完整的模型權重到輸出目錄

4. **✅ 可以恢復訓練**
   - Checkpoint 包含 optimizer 和 scheduler 狀態
   - 支持 `resume_from_checkpoint=True`

---

## 🎯 建議

1. **監控保存過程**
   ```bash
   # 實時監控
   watch -n 30 /home/u3679051/llava/scripts/monitor_finetune.sh
   
   # 查看保存的檔案
   watch -n 60 'ls -lh checkpoints/llava-gptoss-20b-finetune/'
   ```

2. **預估磁盤空間**
   - 每個 checkpoint 約 40-80 GB (GPT-OSS 20B 模型)
   - 由於 `save_total_limit=1`，總計需要約 80-160 GB

3. **訓練完成後驗證**
   ```bash
   # 檢查最終模型檔案
   ls -lh checkpoints/llava-gptoss-20b-finetune/
   
   # 驗證模型可載入
   python -c "from transformers import AutoConfig; config = AutoConfig.from_pretrained('./checkpoints/llava-gptoss-20b-finetune'); print(config)"
   ```

---

## 📊 預計時間軸

| 步數 | 事件 | 預計時間 |
|------|------|---------|
| 0 | 訓練開始 | 22:03 (已開始) |
| 5000 | 第一個 checkpoint 保存 | 約訓練 6-8 小時後 |
| 10000+ | 訓練結束 + 最終模型保存 | 約訓練 12-16 小時後 |

---

**結論**: 您的訓練腳本和代碼的模型保存機制**完全正確**，無需修改。訓練過程中會自動保存 checkpoint，訓練結束後會保存最終完整模型。請放心！✅
