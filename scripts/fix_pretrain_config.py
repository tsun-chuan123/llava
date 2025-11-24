#!/usr/bin/env python3
"""
修復 pretrain checkpoint 的配置
解決 finetune 時 loss=0 的問題
"""

import json
import os
import shutil
from datetime import datetime

def fix_config():
    checkpoint_path = "./checkpoints/llava-gptoss-20b-pretrain"
    config_file = os.path.join(checkpoint_path, "config.json")
    
    if not os.path.exists(config_file):
        print(f"❌ 錯誤: 找不到配置文件 {config_file}")
        return False
    
    # 備份原始文件
    backup_file = config_file + f".backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(config_file, backup_file)
    print(f"✓ 已備份原始配置到: {backup_file}")
    
    # 讀取配置
    with open(config_file, 'r') as f:
        config = json.load(f)
    
    print(f"\n修改前的配置:")
    print(f"  tune_mm_mlp_adapter: {config.get('tune_mm_mlp_adapter', 'N/A')}")
    print(f"  freeze_mm_mlp_adapter: {config.get('freeze_mm_mlp_adapter', 'N/A')}")
    print(f"  freeze_backbone: {config.get('freeze_backbone', 'N/A')}")
    
    # 修改配置
    changes = []
    if config.get('tune_mm_mlp_adapter', False):
        config['tune_mm_mlp_adapter'] = False
        changes.append('tune_mm_mlp_adapter: True → False')
    
    if config.get('freeze_mm_mlp_adapter', False):
        config['freeze_mm_mlp_adapter'] = False
        changes.append('freeze_mm_mlp_adapter: True → False')
    
    if not changes:
        print("\n✓ 配置已經是正確的,無需修改")
        # 刪除備份
        os.remove(backup_file)
        return True
    
    # 保存修改後的配置
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n修改後的配置:")
    print(f"  tune_mm_mlp_adapter: {config['tune_mm_mlp_adapter']}")
    print(f"  freeze_mm_mlp_adapter: {config['freeze_mm_mlp_adapter']}")
    print(f"  freeze_backbone: {config.get('freeze_backbone', False)}")
    
    print(f"\n✅ 配置已修復!")
    print(f"\n修改內容:")
    for change in changes:
        print(f"  • {change}")
    
    print(f"\n現在可以重新執行 finetune 腳本:")
    print(f"  ./scripts/v1_5/finetune_gptoss_lora.sh")
    
    return True

if __name__ == "__main__":
    import sys
    success = fix_config()
    sys.exit(0 if success else 1)
