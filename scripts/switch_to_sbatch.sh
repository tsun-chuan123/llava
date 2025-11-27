#!/bin/bash

# 快速切換到 sbatch 模式

echo "準備取消當前 salloc 作業並切換到 sbatch..."
echo ""

# 顯示當前作業
echo "當前作業:"
squeue -u u3679051
echo ""

read -p "確定要取消並重新提交嗎? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    # 取消當前作業
    echo "取消作業..."
    JOBID=$(squeue -u u3679051 -h -o "%i" | head -1)
    if [ -n "$JOBID" ]; then
        scancel $JOBID
        echo "已取消作業 $JOBID"
    fi
    
    # 等待一下
    sleep 2
    
    # 提交新的 sbatch 作業
    echo "提交 sbatch 作業（12 小時時限）..."
    sbatch scripts/v1_5/sbatch_pretrain_gptoss.sh
    
    echo ""
    echo "完成！使用以下命令查看狀態:"
    echo "  squeue -u u3679051"
    echo "  tail -f logs/pretrain_*.out"
else
    echo "已取消操作"
fi
