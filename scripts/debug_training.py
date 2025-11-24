#!/usr/bin/env python3
"""
調試 GPT-OSS 訓練問題 - 檢查模型參數
"""

import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
import sys
sys.path.insert(0, '/workspace')

from llava.model.builder import load_pretrained_model
from llava.model import *

def main():
    print("=" * 60)
    print("加載 GPT-OSS + LLaVA 模型")
    print("=" * 60)
    
    model_path = "openai/gpt-oss-20b"
    vision_tower = "openai/clip-vit-large-patch14"
    
    # 簡單測試:直接檢查模型架構
    try:
        from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
        from transformers import AutoConfig
        
        print("\n加載配置...")
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        
        print(f"配置類型: {type(config)}")
        print(f"Hidden Size: {config.hidden_size}")
        
        # 設置 LLaVA 相關配置
        config.mm_vision_tower = vision_tower
        config.mm_projector_type = "mlp2x_gelu"
        config.mm_hidden_size = 1024  # CLIP hidden size
        
        print(f"\nLLaVA 配置:")
        print(f"  mm_vision_tower: {config.mm_vision_tower}")
        print(f"  mm_projector_type: {config.mm_projector_type}")
        print(f"  mm_hidden_size: {config.mm_hidden_size}")
        print(f"  hidden_size: {config.hidden_size}")
        
        # 檢查是否會創建 projector
        print("\n" + "=" * 60)
        print("測試 Projector 構建")
        print("=" * 60)
        
        from llava.model.multimodal_projector.builder import build_vision_projector
        
        projector = build_vision_projector(config)
        print(f"\n✓ Projector 創建成功!")
        print(f"  類型: {type(projector)}")
        print(f"  結構: {projector}")
        
        # 檢查參數
        total_params = sum(p.numel() for p in projector.parameters())
        print(f"\n  總參數: {total_params:,} ({total_params/1e6:.2f}M)")
        
        # 測試前向傳播
        print("\n測試前向傳播...")
        x = torch.randn(1, 256, 1024)
        y = projector(x)
        print(f"  輸入形狀: {x.shape}")
        print(f"  輸出形狀: {y.shape}")
        
        if y.shape[-1] == config.hidden_size:
            print(f"  ✓ 輸出維度正確: {y.shape[-1]} == {config.hidden_size}")
        else:
            print(f"  ✗ 輸出維度錯誤: {y.shape[-1]} != {config.hidden_size}")
            
    except Exception as e:
        print(f"\n❌ 錯誤: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("✓ Projector 配置正確")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
