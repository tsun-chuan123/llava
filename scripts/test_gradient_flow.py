#!/usr/bin/env python3
"""
直接測試 GPT-OSS + LLaVA 的梯度流
"""

import torch
import sys
sys.path.insert(0, '/workspace')

from transformers import AutoConfig, AutoTokenizer
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM

def test_gradient_flow():
    print("=" * 70)
    print("測試 GPT-OSS + LLaVA Projector 梯度流")
    print("=" * 70)
    
    model_path = "openai/gpt-oss-20b"
    vision_tower = "openai/clip-vit-large-patch14"
    
    print("\n1. 加載模型配置...")
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.mm_vision_tower = vision_tower
    config.mm_projector_type = "mlp2x_gelu"
    config.mm_hidden_size = 1024
    config.tune_mm_mlp_adapter = True
    
    print(f"   Hidden Size: {config.hidden_size}")
    print(f"   Vision Hidden: {config.mm_hidden_size}")
    
    print("\n2. 創建簡化模型 (只測試 projector)...")
    from llava.model.multimodal_projector.builder import build_vision_projector
    
    projector = build_vision_projector(config)
    print(f"   Projector: {projector}")
    
    # 檢查參數是否可訓練
    trainable = sum(p.numel() for p in projector.parameters() if p.requires_grad)
    total = sum(p.numel() for p in projector.parameters())
    print(f"   可訓練參數: {trainable:,} / {total:,}")
    
    print("\n3. 測試前向和反向傳播...")
    
    # 模擬來自 vision_tower 的輸出 (凍結狀態)
    batch_size = 2
    seq_len = 256
    vision_features = torch.randn(batch_size, seq_len, 1024, requires_grad=False)
    
    print(f"   輸入 (vision features): shape={vision_features.shape}, requires_grad={vision_features.requires_grad}")
    
    # 模擬 tune_mm_mlp_adapter 模式:detach 並重新啟用梯度
    vision_features_detached = vision_features.detach()
    vision_features_detached.requires_grad_(True)
    
    print(f"   處理後: shape={vision_features_detached.shape}, requires_grad={vision_features_detached.requires_grad}")
    
    # 通過 projector
    output = projector(vision_features_detached)
    print(f"   輸出 (projector): shape={output.shape}, requires_grad={output.requires_grad}")
    
    # 計算假的 loss
    target = torch.randn_like(output)
    loss = torch.nn.functional.mse_loss(output, target)
    
    print(f"\n4. Loss: {loss.item():.6f}")
    
    # 反向傳播
    loss.backward()
    
    print("\n5. 檢查梯度...")
    has_grad = False
    for name, param in projector.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            print(f"   {name}: grad_norm={grad_norm:.6f}")
            if grad_norm > 0:
                has_grad = True
        else:
            print(f"   {name}: NO GRADIENT!")
    
    print("\n" + "=" * 70)
    if has_grad and loss.item() > 0:
        print("✅ 梯度流測試通過!")
        print("   - Loss > 0")
        print("   - Projector 有梯度")
        print("\n建議:檢查實際訓練時 images 是否正確傳入")
        return True
    else:
        print("❌ 梯度流測試失敗!")
        if loss.item() == 0:
            print("   - Loss = 0 (可能數據有問題)")
        if not has_grad:
            print("   - Projector 沒有梯度")
        return False


if __name__ == "__main__":
    success = test_gradient_flow()
    sys.exit(0 if success else 1)
