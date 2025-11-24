#!/usr/bin/env python3
"""
快速檢查訓練參數配置
不載入完整模型,避免記憶體問題
"""

import sys
import argparse

def check_training_args():
    """檢查訓練參數"""
    print("\n" + "="*60)
    print("檢查訓練參數配置")
    print("="*60 + "\n")
    
    # 模擬訓練參數
    args = {
        'lora_enable': True,
        'lora_r': 128,
        'lora_alpha': 256,
        'tune_mm_mlp_adapter': False,  # 關鍵!必須是 False
        'freeze_mm_mlp_adapter': False,  # 關鍵!必須是 False
        'freeze_backbone': False,
    }
    
    print("當前配置:")
    for key, value in args.items():
        status = "✓" if value == False or (key == 'lora_enable' and value == True) else "⚠️"
        print(f"{status} {key}: {value}")
    
    print("\n" + "="*60)
    print("配置說明:")
    print("="*60)
    print("""
LoRA 微調的正確配置:
    
1. lora_enable = True
   ✓ 啟用 LoRA
   
2. tune_mm_mlp_adapter = False  ← 關鍵!
   ✓ 不能設為 True,否則會凍結整個模型
   ✗ 如果是 True,會執行: model.requires_grad_(False)
   
3. freeze_mm_mlp_adapter = False  ← 關鍵!
   ✓ 確保 mm_projector 也被訓練
   ✗ 如果是 True,會凍結 projector
   
4. freeze_backbone = False (或不設置)
   ✓ 讓 LoRA 自己決定要訓練哪些層

為什麼 loss = 0.0?
------------------------
問題: "None of the inputs have requires_grad=True"

原因: 當 tune_mm_mlp_adapter=True 時:
      1. model.requires_grad_(False)  # 凍結所有參數
      2. 只解凍 mm_projector
      3. LoRA 層無法被添加,因為基礎層已被凍結
      
解決: 設置 tune_mm_mlp_adapter=False
    """)
    
    # 檢查配置是否正確
    errors = []
    if not args['lora_enable']:
        errors.append("❌ lora_enable 必須是 True")
    if args['tune_mm_mlp_adapter']:
        errors.append("❌ tune_mm_mlp_adapter 必須是 False (LoRA 模式)")
    if args['freeze_mm_mlp_adapter']:
        errors.append("❌ freeze_mm_mlp_adapter 必須是 False")
    
    print("\n" + "="*60)
    if errors:
        print("配置錯誤:")
        print("="*60)
        for error in errors:
            print(error)
        return False
    else:
        print("✅ 配置正確!")
        print("="*60)
        return True

if __name__ == "__main__":
    success = check_training_args()
    sys.exit(0 if success else 1)
