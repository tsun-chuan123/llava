#!/usr/bin/env python3
"""
修復 vision_tower 凍結導致的 LoRA 參數被凍結問題
"""

import torch
import transformers
from transformers import CLIPVisionModel
import sys

# 保存原始的 requires_grad_ 方法
original_requires_grad = torch.nn.Module.requires_grad_

def safe_requires_grad(self, requires_grad=True):
    """
    安全的 requires_grad_ 方法
    只凍結當前模塊的參數,不影響其他模塊
    """
    # 只設置直接參數,不遞歸
    for param in self.parameters(recurse=False):
        param.requires_grad = requires_grad
    return self

# Monkey patch
# torch.nn.Module.requires_grad_ = safe_requires_grad

print("""
⚠️  警告: 這個補丁修改了 torch.nn.Module.requires_grad_ 的行為
   
   問題: vision_tower.requires_grad_(False) 會遞歸凍結所有子模塊
   結果: LoRA 層也被凍結了
   
   解決: 修改 requires_grad_ 只凍結直接參數,不遞歸
   
   如要應用此補丁,請在 train.py 開頭添加:
   
   import torch
   
   original_requires_grad = torch.nn.Module.requires_grad_
   
   def safe_requires_grad(self, requires_grad=True):
       for param in self.parameters(recurse=False):
           param.requires_grad = requires_grad
       return self
   
   torch.nn.Module.requires_grad_ = safe_requires_grad
""")

# 更好的解決方案:直接修改 clip_encoder.py
print("""
更好的解決方案:
--------------
直接修改 llava/model/multimodal_encoder/clip_encoder.py

第 31 行:
   self.vision_tower.requires_grad_(False)
   
改為:
   for p in self.vision_tower.parameters():
       p.requires_grad = False

這樣只凍結 vision_tower 的參數,不會影響其他模塊
""")
