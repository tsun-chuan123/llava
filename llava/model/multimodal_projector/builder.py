import torch
import torch.nn as nn
import re


class IdentityMap(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        return x

    @property
    def config(self):
        return {"mm_projector_type": 'identity'}


class SimpleResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pre_norm = nn.LayerNorm(channels)

        self.proj = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels)
        )
    def forward(self, x):
        x = self.pre_norm(x)
        return x + self.proj(x)


class ConvProjector(nn.Module):
    """Depthwise + 1x1 Convolutional projector for segmentation tasks.
    
    Architecture:
    1. 3x3 Depthwise Conv (groups=channels) - Preserves local spatial context
    2. GELU activation
    3. 1x1 Conv - Maps channels (1024 -> 2880)
    4. GELU activation
    
    This pattern is used in Mask2Former, SegFormer, MobileNet for vision tasks.
    Maintains 2D spatial layout critical for segmentation/keypoint detection.
    """
    def __init__(self, mm_hidden_size, hidden_size):
        super().__init__()
        self.conv = nn.Sequential(
            # Depthwise 3x3 conv: captures local receptive field (edges, curves)
            nn.Conv2d(mm_hidden_size, mm_hidden_size, kernel_size=3, padding=1, groups=mm_hidden_size),
            nn.GELU(),
            # 1x1 conv: channel mapping 1024 -> 2880
            nn.Conv2d(mm_hidden_size, hidden_size, kernel_size=1),
            nn.GELU(),
        )
        
    def forward(self, x):
        # x shape: [B, N, C] where N = num_patches, C = mm_hidden_size (1024)
        # For CLIP ViT-L/14 with 336x336: N = 576 (24x24)
        
        B, N, C = x.shape
        
        # Calculate spatial dimensions (assume square)
        hw = int(N ** 0.5)
        assert hw * hw == N, f"num_patches must be square, got {N}"
        
        # Reshape to 2D: [B, C, H, W]
        x = x.permute(0, 2, 1).reshape(B, C, hw, hw)
        
        # Apply depthwise + 1x1 conv: [B, hidden_size, H, W]
        x = self.conv(x)
        
        # Reshape back to sequence: [B, N, hidden_size]
        x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)
        
        return x
    
    @property
    def config(self):
        return {"mm_projector_type": 'conv'}


def build_vision_projector(config, delay_load=False, **kwargs):
    projector_type = getattr(config, 'mm_projector_type', 'linear')

    if projector_type == 'linear':
        return nn.Linear(config.mm_hidden_size, config.hidden_size)

    mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', projector_type)
    if mlp_gelu_match:
        mlp_depth = int(mlp_gelu_match.group(1))
        modules = [nn.Linear(config.mm_hidden_size, config.hidden_size)]
        for _ in range(1, mlp_depth):
            modules.append(nn.GELU())
            modules.append(nn.Linear(config.hidden_size, config.hidden_size))
        return nn.Sequential(*modules)

    if projector_type == 'identity':
        return IdentityMap()
    
    if projector_type == 'conv':
        return ConvProjector(config.mm_hidden_size, config.hidden_size)

    raise ValueError(f'Unknown projector type: {projector_type}')
