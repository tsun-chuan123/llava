#!/usr/bin/env python3
"""
檢查模型的可訓練參數
用於診斷為什麼訓練時 loss 和 grad_norm 都是 0
"""

import torch
import transformers
from peft import LoraConfig, get_peft_model
import sys
sys.path.append('/workspace')

def count_parameters(model):
    """計算模型參數數量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{'='*60}")
    print(f"總參數數量: {total_params:,}")
    print(f"可訓練參數數量: {trainable_params:,}")
    print(f"可訓練參數比例: {100 * trainable_params / total_params:.2f}%")
    print(f"{'='*60}\n")
    
    return total_params, trainable_params

def print_trainable_layers(model, max_layers=50):
    """打印可訓練的層"""
    print("\n可訓練的層:")
    print(f"{'='*60}")
    
    trainable_layers = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_layers.append((name, param.numel(), param.dtype))
    
    if len(trainable_layers) == 0:
        print("❌ 錯誤: 沒有可訓練的參數!")
        return False
    
    print(f"找到 {len(trainable_layers)} 個可訓練層\n")
    
    for i, (name, numel, dtype) in enumerate(trainable_layers[:max_layers]):
        print(f"{i+1}. {name}")
        print(f"   參數數量: {numel:,}, dtype: {dtype}")
    
    if len(trainable_layers) > max_layers:
        print(f"\n... 還有 {len(trainable_layers) - max_layers} 個層")
    
    print(f"{'='*60}\n")
    return True

def find_all_linear_names(model):
    """找到所有線性層的名稱(用於 LoRA)"""
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler']
    
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names:
        lora_module_names.remove('lm_head')
    
    return list(lora_module_names)

def main():
    print("\n" + "="*60)
    print("開始檢查 GPT-OSS + LoRA 模型配置")
    print("="*60 + "\n")
    
    # 載入基礎模型
    print("1. 載入基礎模型...")
    model_name = "openai/gpt-oss-20b"
    
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="cpu",  # 使用 CPU 避免 OOM
            low_cpu_mem_usage=True
        )
        print("✓ 基礎模型載入成功\n")
    except Exception as e:
        print(f"✗ 載入基礎模型失敗: {e}\n")
        return
    
    # 計算基礎模型參數
    print("2. 基礎模型參數統計:")
    base_total, base_trainable = count_parameters(model)
    
    # 凍結基礎模型(模擬預訓練後的狀態)
    print("3. 凍結基礎模型...")
    model.requires_grad_(False)
    frozen_total, frozen_trainable = count_parameters(model)
    
    if frozen_trainable > 0:
        print("⚠️  警告: 凍結後仍有可訓練參數!")
    else:
        print("✓ 所有參數已凍結\n")
    
    # 應用 LoRA
    print("4. 應用 LoRA 配置...")
    target_modules = find_all_linear_names(model)
    print(f"   LoRA 目標模組: {target_modules}\n")
    
    lora_config = LoraConfig(
        r=128,
        lora_alpha=256,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    try:
        model = get_peft_model(model, lora_config)
        print("✓ LoRA 應用成功\n")
    except Exception as e:
        print(f"✗ LoRA 應用失敗: {e}\n")
        return
    
    # 計算 LoRA 後的參數
    print("5. LoRA 模型參數統計:")
    lora_total, lora_trainable = count_parameters(model)
    
    if lora_trainable == 0:
        print("\n❌ 嚴重錯誤: LoRA 應用後沒有可訓練參數!")
        print("   這就是為什麼 loss 和 grad_norm 都是 0.0")
        print_trainable_layers(model)
        return False
    else:
        print("✓ LoRA 應用後有可訓練參數\n")
    
    # 打印可訓練層
    has_trainable = print_trainable_layers(model, max_layers=20)
    
    # 總結
    print("\n" + "="*60)
    print("診斷總結:")
    print("="*60)
    print(f"基礎模型總參數: {base_total:,}")
    print(f"LoRA 增加參數: {lora_total - base_total:,}")
    print(f"可訓練參數: {lora_trainable:,}")
    print(f"可訓練比例: {100 * lora_trainable / lora_total:.4f}%")
    
    if has_trainable and lora_trainable > 0:
        print("\n✅ 模型配置正確,應該可以正常訓練")
    else:
        print("\n❌ 模型配置有問題,需要修復")
    
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
