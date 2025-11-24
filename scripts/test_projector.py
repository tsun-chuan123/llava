#!/usr/bin/env python3
"""
測試 GPT-OSS Projector 是否正確初始化和訓練
"""

import torch
import torch.nn as nn

class TestProjector:
    def __init__(self):
        self.vision_hidden = 1024
        self.llm_hidden = 2880
        
    def create_mlp2x_gelu(self):
        """創建 mlp2x_gelu projector"""
        return nn.Sequential(
            nn.Linear(self.vision_hidden, self.llm_hidden),
            nn.GELU(),
            nn.Linear(self.llm_hidden, self.llm_hidden)
        )
    
    def test_forward_pass(self):
        """測試前向傳播"""
        print("=" * 60)
        print("測試 Projector 前向傳播")
        print("=" * 60)
        
        projector = self.create_mlp2x_gelu()
        
        # 模擬 CLIP 輸出 (batch_size=2, seq_len=257, hidden=1024)
        # 257 = 1 (CLS token) + 256 (16x16 patches for 224x224 image with patch_size=14)
        batch_size = 2
        seq_len = 257
        
        vision_features = torch.randn(batch_size, seq_len, self.vision_hidden)
        
        print(f"\n輸入形狀: {vision_features.shape}")
        print(f"輸入範圍: [{vision_features.min():.3f}, {vision_features.max():.3f}]")
        
        # 前向傳播
        output = projector(vision_features)
        
        print(f"\n輸出形狀: {output.shape}")
        print(f"輸出範圍: [{output.min():.3f}, {output.max():.3f}]")
        
        # 檢查形狀
        expected_shape = (batch_size, seq_len, self.llm_hidden)
        if output.shape == expected_shape:
            print(f"\n✅ 輸出形狀正確: {output.shape}")
        else:
            print(f"\n❌ 輸出形狀錯誤: 期望 {expected_shape}, 實際 {output.shape}")
            return False
            
        return True
    
    def test_gradient_flow(self):
        """測試梯度流動"""
        print("\n" + "=" * 60)
        print("測試梯度流動")
        print("=" * 60)
        
        projector = self.create_mlp2x_gelu()
        
        # 創建輸入和目標
        vision_features = torch.randn(2, 257, self.vision_hidden, requires_grad=True)
        target = torch.randn(2, 257, self.llm_hidden)
        
        # 前向傳播
        output = projector(vision_features)
        
        # 計算簡單的 MSE loss
        loss = nn.functional.mse_loss(output, target)
        
        print(f"\nLoss: {loss.item():.6f}")
        
        # 反向傳播
        loss.backward()
        
        # 檢查每一層的梯度
        has_gradient = True
        for i, layer in enumerate(projector):
            if isinstance(layer, nn.Linear):
                if layer.weight.grad is not None:
                    grad_norm = layer.weight.grad.norm().item()
                    print(f"\nLayer {i} ({layer.__class__.__name__}):")
                    print(f"  Weight shape: {layer.weight.shape}")
                    print(f"  Gradient norm: {grad_norm:.6f}")
                    
                    if grad_norm == 0:
                        print(f"  ⚠️  梯度為零!")
                        has_gradient = False
                else:
                    print(f"\nLayer {i}: 沒有梯度!")
                    has_gradient = False
        
        if has_gradient:
            print(f"\n✅ 所有層都有梯度流動")
        else:
            print(f"\n❌ 某些層沒有梯度!")
            
        return has_gradient
    
    def test_parameter_count(self):
        """測試參數數量"""
        print("\n" + "=" * 60)
        print("測試參數數量")
        print("=" * 60)
        
        projector = self.create_mlp2x_gelu()
        
        total_params = sum(p.numel() for p in projector.parameters())
        trainable_params = sum(p.numel() for p in projector.parameters() if p.requires_grad)
        
        print(f"\n總參數: {total_params:,} ({total_params/1e6:.2f}M)")
        print(f"可訓練參數: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        
        # 預期參數量
        expected_params = (1024 * 2880 + 2880) + (2880 * 2880 + 2880)
        
        if total_params == expected_params:
            print(f"✅ 參數數量正確")
        else:
            print(f"❌ 參數數量錯誤: 期望 {expected_params:,}, 實際 {total_params:,}")
            
        return total_params == expected_params


def main():
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║  GPT-OSS Projector 測試                                 ║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    tester = TestProjector()
    
    # 運行所有測試
    test1 = tester.test_forward_pass()
    test2 = tester.test_gradient_flow()
    test3 = tester.test_parameter_count()
    
    # 總結
    print("\n" + "=" * 60)
    print("測試總結")
    print("=" * 60)
    
    all_passed = test1 and test2 and test3
    
    if all_passed:
        print("\n✅ 所有測試通過!")
        print("\nProjector 配置正確,可以開始訓練。")
        print("\n使用以下命令開始訓練:")
        print("  ./scripts/v1_5/pretrain_gptoss_fixed.sh")
    else:
        print("\n❌ 某些測試失敗")
        print("\n請檢查 Projector 配置")
    
    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
