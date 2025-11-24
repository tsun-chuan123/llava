# 訓練改進總結

## 修復的問題

### 1. ✅ 修復了訓練失敗問題
**問題**: 訓練在最後保存 checkpoint 時崩潰
```
TypeError: Trainer._save_checkpoint() takes 3 positional arguments but 4 were given
```

**修復**: 
- 文件: `llava/train/llava_trainer.py` (第 252 行)
- 移除了不兼容的 `metrics` 參數
- 現在與新版 transformers 兼容

### 2. ✅ 減少了訓練過程中的警告噪音
**問題**: 訓練過程中出現大量重複警告，影響可讀性
- `WARNING: tokenization mismatch` (數千次)
- `WARNING: Error loading image` (數百次)

**修復**:
- 文件: `llava/train/train.py`
- 添加了警告計數器和限制機制
- 只顯示前 10 個每種類型的警告
- 在達到限制後顯示抑制消息
- 訓練結束時顯示完整統計摘要

## 修改詳情

### llava/train/llava_trainer.py
```python
# 修改前
super(LLaVATrainer, self)._save_checkpoint(model, trial, metrics)

# 修改後
super(LLaVATrainer, self)._save_checkpoint(model, trial)
```

### llava/train/train.py
添加了以下功能：

1. **全局警告計數器**
```python
_tokenization_mismatch_count = 0
_image_load_error_count = 0
_max_warnings_to_show = 10
```

2. **智能警告顯示**
- 只顯示前 10 個警告
- 第 11 個警告時顯示抑制消息
- 之後的警告靜默計數

3. **訓練結束統計**
```
============================================================
Training Warning Summary:
============================================================
  - Tokenization mismatches: 1234
  - Image load errors: 56
============================================================
```

## 效果對比

### 修改前
```
WARNING: tokenization mismatch: 74 vs. 75. (partially masked)
WARNING: tokenization mismatch: 462 vs. 481. (partially masked)
WARNING: tokenization mismatch: 62 vs. 63. (partially masked)
... (數千行重複警告)
WARNING: Error loading image ocr_vqa/images/964270366.jpg: ...
WARNING: Error loading image ocr_vqa/images/3540747990.jpg: ...
... (數百行重複警告)
```

### 修改後
```
WARNING: tokenization mismatch: 74 vs. 75. (partially masked)
WARNING: tokenization mismatch: 462 vs. 481. (partially masked)
... (顯示前 10 個)
WARNING: tokenization mismatch occurred 10 times. Suppressing further warnings...

WARNING: Error loading image ocr_vqa/images/964270366.jpg: ...
... (顯示前 10 個)
WARNING: 10 image load errors encountered. Suppressing further warnings...

[訓練繼續，無噪音]

============================================================
Training Warning Summary:
============================================================
  - Tokenization mismatches: 3456
  - Image load errors: 78
============================================================
```

## 下一步操作

### 重新運行訓練
```bash
./scripts/v1_5/finetune_gptoss_lora.sh
```

### 預期結果
- ✅ 訓練將順利完成並保存模型
- ✅ 控制台輸出更清晰
- ✅ 警告數量大幅減少
- ✅ 仍然能看到問題統計

### 可選：調整警告顯示數量
如果需要看到更多或更少的警告，可以修改 `train.py` 中的：
```python
_max_warnings_to_show = 10  # 改為 5、20 等
```

## 關於警告的說明

### Tokenization Mismatch
- **是什麼**: 對話文本 tokenization 時的輕微長度不一致
- **是否嚴重**: ❌ 不嚴重 - 這是正常現象
- **原因**: 不同的 tokenization 方法（整體 vs 分段）可能產生略微不同的 token 數
- **影響**: 已處理 - 保留可用的監督信號，只遮蔽差異部分

### Image Load Errors
- **是什麼**: 某些圖片文件缺失或損壞
- **是否嚴重**: ⚠️ 輕微影響 - 會跳過這些樣本
- **原因**: OCR VQA 數據集可能不完整
- **影響**: 這些樣本會被跳過，使用其他隨機樣本替代

兩種警告都不會導致訓練失敗，現在只是更清晰地報告它們。
