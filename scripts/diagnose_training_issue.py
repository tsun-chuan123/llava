#!/usr/bin/env python3
"""
診斷 LLaVA GPT-OSS 訓練中 loss=0 的問題
並提供修復建議
"""

import sys
import os

def check_pretrain_config():
    """檢查 pretrain checkpoint 的配置"""
    print("\n" + "="*70)
    print("診斷 LLaVA GPT-OSS 訓練問題: loss = 0.0, grad_norm = 0.0")
    print("="*70 + "\n")
    
    checkpoint_path = "./checkpoints/llava-gptoss-20b-pretrain"
    config_file = os.path.join(checkpoint_path, "config.json")
    
    if os.path.exists(config_file):
        import json
        print(f"✓ 找到配置文件: {config_file}\n")
        
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        print("關鍵配置:")
        print("-" * 70)
        
        problematic = []
        
        # 檢查可能導致問題的配置
        if config.get('tune_mm_mlp_adapter'):
            print(f"❌ tune_mm_mlp_adapter: {config['tune_mm_mlp_adapter']}")
            problematic.append('tune_mm_mlp_adapter')
        else:
            print(f"✓  tune_mm_mlp_adapter: {config.get('tune_mm_mlp_adapter', False)}")
        
        if config.get('freeze_mm_mlp_adapter'):
            print(f"❌ freeze_mm_mlp_adapter: {config['freeze_mm_mlp_adapter']}")
            problematic.append('freeze_mm_mlp_adapter')
        else:
            print(f"✓  freeze_mm_mlp_adapter: {config.get('freeze_mm_mlp_adapter', False)}")
        
        if config.get('freeze_backbone'):
            print(f"⚠️  freeze_backbone: {config['freeze_backbone']}")
        else:
            print(f"✓  freeze_backbone: {config.get('freeze_backbone', False)}")
        
        print(f"   mm_projector_type: {config.get('mm_projector_type', 'N/A')}")
        print(f"   mm_vision_select_layer: {config.get('mm_vision_select_layer', 'N/A')}")
        
        if problematic:
            print("\n" + "="*70)
            print("❌ 問題診斷")
            print("="*70)
            print(f"""
發現問題配置: {', '.join(problematic)}

原因分析:
-----------
1. Pretrain 階段設置了 tune_mm_mlp_adapter=True
   這是正確的,因為預訓練時只訓練 mm_projector

2. 但是這個配置被保存到了 config.json

3. Finetune 時載入模型,這個配置會被讀取

4. 在 train.py 第 944-949 行:
   if model_args.tune_mm_mlp_adapter:
       model.requires_grad_(False)  # ← 凍結所有參數!
       for p in model.get_model().mm_projector.parameters():
           p.requires_grad = True
   
5. 這會在 LoRA 應用之後再次凍結模型,導致 LoRA 層無法訓練

解決方案:
--------
方法 1 (推薦): 修改 config.json
   手動編輯: {config_file}
   設置: "tune_mm_mlp_adapter": false

方法 2: 使用 QLoRA (4-bit 量化)
   --bits 4 --lora_enable True
   量化模式會使用 prepare_model_for_kbit_training,避免這個問題

方法 3: 在命令行明確指定 (但可能無效,因為 config 優先)
   --tune_mm_mlp_adapter False --freeze_mm_mlp_adapter False
            """)
        else:
            print("\n✅ 配置看起來正常")
    else:
        print(f"⚠️  未找到配置文件: {config_file}")
        print("   這可能不是問題的原因")
    
    print("\n" + "="*70)
    print("核心問題總結")
    print("="*70)
    print("""
錯誤訊息: "None of the inputs have requires_grad=True. Gradients will be None"

根本原因:
  訓練代碼中 vision module 初始化時會檢查 tune_mm_mlp_adapter
  如果為 True,會執行 model.requires_grad_(False) 凍結所有參數
  這發生在 LoRA 應用之後,覆蓋了 LoRA 的設定

執行順序:
  1. 載入模型 (包括 config.json 中的 tune_mm_mlp_adapter=True)
  2. 應用 LoRA → 添加可訓練的 LoRA 層
  3. 初始化 vision modules → model.requires_grad_(False) ← 問題在這!
  4. 結果: 所有參數(包括 LoRA)都被凍結

建議操作:
  立即執行以下命令修復 config.json:
  
  python3 scripts/fix_pretrain_config.py
  
  或手動編輯 config.json,設置:
  "tune_mm_mlp_adapter": false
  "freeze_mm_mlp_adapter": false
    """)
    print("="*70 + "\n")

if __name__ == "__main__":
    check_pretrain_config()
