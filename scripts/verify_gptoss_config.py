#!/usr/bin/env python3
"""
驗證 GPT-OSS + LLaVA Projector 配置
檢查 hidden_size 匹配和 projector 初始化
"""

import torch
from transformers import AutoConfig, AutoTokenizer
import sys

def check_model_config(model_name="openai/gpt-oss-20b"):
    """檢查模型配置"""
    print("=" * 60)
    print(f"檢查模型: {model_name}")
    print("=" * 60)
    
    try:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        
        print(f"\n✓ 模型類型: {config.model_type}")
        print(f"✓ Hidden Size: {config.hidden_size}")
        print(f"✓ Intermediate Size: {getattr(config, 'intermediate_size', 'N/A')}")
        print(f"✓ Num Hidden Layers: {config.num_hidden_layers}")
        print(f"✓ Num Attention Heads: {config.num_attention_heads}")
        
        if hasattr(config, 'vocab_size'):
            print(f"✓ Vocab Size: {config.vocab_size}")
        
        return config.hidden_size
        
    except Exception as e:
        print(f"\n✗ 錯誤: {e}")
        return None


def check_vision_tower(vision_model="openai/clip-vit-large-patch14"):
    """檢查 Vision Tower 配置"""
    print("\n" + "=" * 60)
    print(f"檢查 Vision Tower: {vision_model}")
    print("=" * 60)
    
    try:
        config = AutoConfig.from_pretrained(vision_model)
        
        print(f"\n✓ 模型類型: {config.model_type}")
        
        # CLIP 的 hidden_size 在 vision_config 中
        if hasattr(config, 'vision_config'):
            vision_config = config.vision_config
            hidden_size = vision_config.hidden_size
        elif hasattr(config, 'hidden_size'):
            hidden_size = config.hidden_size
        else:
            # CLIP ViT-L/14 的標準配置
            hidden_size = 1024
            print(f"⚠️  使用默認 hidden_size: {hidden_size}")
        
        print(f"✓ Hidden Size: {hidden_size}")
        
        if hasattr(config, 'vision_config'):
            print(f"✓ Image Size: {vision_config.image_size}")
            print(f"✓ Patch Size: {vision_config.patch_size}")
            print(f"✓ Num Hidden Layers: {vision_config.num_hidden_layers}")
        
        return hidden_size
        
    except Exception as e:
        print(f"\n✗ 錯誤: {e}")
        return None


def simulate_projector(vision_hidden_size, llm_hidden_size, projector_type="mlp2x_gelu"):
    """模擬 Projector 初始化"""
    print("\n" + "=" * 60)
    print("模擬 Projector 初始化")
    print("=" * 60)
    
    print(f"\nProjector Type: {projector_type}")
    print(f"Input (Vision): {vision_hidden_size}")
    print(f"Output (LLM): {llm_hidden_size}")
    
    if projector_type == "mlp2x_gelu":
        print(f"\n層結構:")
        print(f"  Layer 1: Linear({vision_hidden_size} → {llm_hidden_size})")
        print(f"  Layer 2: GELU()")
        print(f"  Layer 3: Linear({llm_hidden_size} → {llm_hidden_size})")
        
        # 計算參數量
        params_layer1 = vision_hidden_size * llm_hidden_size + llm_hidden_size
        params_layer2 = llm_hidden_size * llm_hidden_size + llm_hidden_size
        total_params = params_layer1 + params_layer2
        
        print(f"\n參數量:")
        print(f"  Layer 1: {params_layer1:,} 參數")
        print(f"  Layer 3: {params_layer2:,} 參數")
        print(f"  總計: {total_params:,} 參數 ({total_params/1e6:.2f}M)")
        
    return True


def check_tokenizer(model_name="openai/gpt-oss-20b"):
    """檢查 Tokenizer 配置"""
    print("\n" + "=" * 60)
    print("檢查 Tokenizer")
    print("=" * 60)
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        print(f"\n✓ Vocab Size: {len(tokenizer)}")
        print(f"✓ BOS Token: {tokenizer.bos_token} (ID: {tokenizer.bos_token_id})")
        print(f"✓ EOS Token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
        print(f"✓ PAD Token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
        print(f"✓ UNK Token: {tokenizer.unk_token} (ID: {tokenizer.unk_token_id})")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 錯誤: {e}")
        return False


def main():
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║  GPT-OSS + LLaVA 配置驗證工具                           ║")
    print("╚" + "=" * 58 + "╝")
    
    # 檢查 LLM
    llm_hidden = check_model_config("openai/gpt-oss-20b")
    
    # 檢查 Vision Tower
    vision_hidden = check_vision_tower("openai/clip-vit-large-patch14")
    
    # 檢查 Tokenizer
    check_tokenizer("openai/gpt-oss-20b")
    
    # 模擬 Projector
    if llm_hidden and vision_hidden:
        simulate_projector(vision_hidden, llm_hidden)
        
        # 最終總結
        print("\n" + "=" * 60)
        print("配置總結")
        print("=" * 60)
        
        print(f"\n✅ 配置檢測完成!")
        print(f"   CLIP ViT-L/14: {vision_hidden} → GPT-OSS-20B: {llm_hidden}")
        print(f"   Projector 將訓練 {vision_hidden}→{llm_hidden} 的映射")
        print(f"\n實際配置:")
        print(f"   - GPT-OSS Hidden Size: {llm_hidden}")
        print(f"   - CLIP Hidden Size: {vision_hidden}")
        print(f"   - Projector: mlp2x_gelu")
        print(f"\n建議的訓練參數 (RTX 5090 32GB):")
        print(f"   - Learning Rate: 1e-3 (projector only)")
        print(f"   - Batch Size: 2-4")
        print(f"   - Gradient Accumulation: 8")
        print(f"   - BF16: True")
        print(f"   - Gradient Checkpointing: True")
    else:
        print("\n❌ 無法獲取模型配置")
        sys.exit(1)
    
    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
