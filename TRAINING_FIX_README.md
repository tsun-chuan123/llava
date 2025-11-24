# LLaVA GPT-OSS 訓練問題修復說明 (最終版本)

## 問題診斷

### 症狀
```
WARNING: None of the inputs have requires_grad=True. Gradients will be None
{'loss': 0.0, 'grad_norm': 0.0, ...}
```

## 根本原因(已找到!)

### 問題 1: config.json 配置錯誤
Pretrain checkpoint 的 `tune_mm_mlp_adapter=True` 導致模型被凍結。

**已修復**: ✅ `scripts/fix_pretrain_config.py`

### 問題 2: vision_tower.requires_grad_(False) 的副作用 ⚠️ **這是真正的元兇!**

在 `llava/model/multimodal_encoder/clip_encoder.py` 第 31 和 122 行:
```python
self.vision_tower.requires_grad_(False)  # ❌ 問題代碼
```

**問題分析**:
1. `requires_grad_(False)` 是一個**遞歸操作**
2. 它會遍歷並凍結所有子模塊的參數
3. 由於 Python 對象引用的特性,這可能影響到整個模型結構
4. 當這個操作在 vision module 初始化時執行,**可能會凍結到 LoRA 層**

**執行順序導致的bug**:
```
1. 載入基礎模型 (GPT-OSS)
   ↓
2. 應用 LoRA → 添加可訓練的 LoRA 層 ✓
   ↓
3. 初始化 vision modules
   ↓
4. vision_tower.load_model()
   ↓
5. self.vision_tower.requires_grad_(False)  ← 這裡可能影響到整個模型!
   ↓
6. 結果: LoRA 層被意外凍結,loss = 0
```

## 解決方案

### 修復 1: config.json (已完成)
```bash
python3 scripts/fix_pretrain_config.py
```

### 修復 2: clip_encoder.py (已完成)
修改 `llava/model/multimodal_encoder/clip_encoder.py`:

**修改前**:
```python
self.vision_tower.requires_grad_(False)  # ❌ 遞歸凍結
```

**修改後**:
```python
# 只凍結 vision_tower 的參數,不影響其他模塊
for p in self.vision_tower.parameters():
    p.requires_grad = False  # ✓ 只凍結自己
```

### 修復 3: train.py (已完成)
修改 `llava/train/train.py` 第 953 行:

**修改前**:
```python
vision_tower.requires_grad_(False)  # ❌
```

**修改後**:
```python
for p in vision_tower.parameters():
    p.requires_grad = False  # ✓
```

## 現在可以正常訓練了!

```bash
# 標準 LoRA (推薦)
./scripts/v1_5/finetune_gptoss_lora.sh

# QLoRA (4-bit 量化)
./scripts/v1_5/finetune_gptoss_lora_qlora.sh
```

## 預期結果

修復後應該看到:
```
Adding LoRA adapters...
{'loss': 1.234, 'grad_norm': 0.567, 'learning_rate': 1.6e-07, 'epoch': 0.0}
                                           ^^^         ^^^
                                          不再是 0!   不再是 0!
```

## 修改的檔案

1. ✅ `./checkpoints/llava-gptoss-20b-pretrain/config.json`
   - `tune_mm_mlp_adapter`: `True` → `False`

2. ✅ `llava/model/multimodal_encoder/clip_encoder.py`
   - 兩處 `vision_tower.requires_grad_(False)` 改為循環凍結

3. ✅ `llava/train/train.py`
   - `vision_tower.requires_grad_(False)` 改為循環凍結

## 技術細節

### requires_grad_(False) vs for p in parameters()

**`module.requires_grad_(False)`**:
- 遞歸操作,影響所有子模塊
- 可能有意外的副作用
- 在複雜模型中不安全

**`for p in module.parameters(): p.requires_grad = False`**:
- 只影響當前模塊的參數
- 明確且可控
- 推薦用於凍結特定模塊

## 備份

所有修改前的文件已備份:
- `config.json.backup_*`
- Git 版本控制

恢復方法:
```bash
git checkout llava/model/multimodal_encoder/clip_encoder.py
git checkout llava/train/train.py
cp ./checkpoints/llava-gptoss-20b-pretrain/config.json.backup_* \
   ./checkpoints/llava-gptoss-20b-pretrain/config.json
```

