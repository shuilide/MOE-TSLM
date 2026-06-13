#!/bin/bash
# ==============================================
# 方向三：SS-LoRA - State-Space LoRA（14数据集批量训练）
# ==============================================
# 在冻结的 GPT Q/K/V 投影上旁路低秩 SSM 模块
# 参数量远小于完整 MambaBlock（减少 50% 以上）

export CUDA_VISIBLE_DEVICES=2
DATA_DIR="./datasets"

# 14个数据集列表
DATASETS=(
#    "ArticularyWordRecognition"
#    "AtrialFibrillation"
#    "BasicMotions"
#    "CharacterTrajectories"
#    "Cricket"
#    "Epilepsy"
#    "ERing"
#    "FingerMovements"
#    "Libras"
#    "NATOPS"
    "PhonemeSpectra"
    "RacketSports"
#    "LSST"
#    "DuckDuckGeese"
)

echo "========================================"
echo "开始 SS-LoRA 批量训练测评（14个数据集）"
echo "========================================"
echo ""

TOTAL=${#DATASETS[@]}
COUNT=0

for DATASET in "${DATASETS[@]}"; do
    COUNT=$((COUNT + 1))
    echo "----------------------------------------"
    echo "[$COUNT/$TOTAL] 正在处理: $DATASET"
    echo "----------------------------------------"
    
    python -u src/main.py \
        --output_dir ./output/SSLoRA/ \
        --data_dir ${DATA_DIR}/${DATASET} \
        --data_class tsra \
        --pattern "TRAIN" \
        --val_pattern "TEST" \
        --task classification \
        --d_model 768 \
        --patch_size 2 \
        --stride 16 \
        --gpt_layers 6 \
        --optimizer AdamW \
        --num_mamba_layers 2 \
        --batch_size 32 \
        --epochs 100 \
        --lr 0.0005 \
        --dropout 0.1 \
        --use_ss_lora \
        --ss_lora_rank 4 \
        --name ${DATASET}_SSLoRA \
        --gpu 0 \
        --seed 42
    
    if [ $? -eq 0 ]; then
        echo "✅ [$COUNT/$TOTAL] $DATASET 训练完成"
    else
        echo " [$COUNT/$TOTAL] $DATASET 训练失败"
    fi
    echo ""
done

echo "========================================"
echo "所有数据集训练测评完成！"
echo "========================================"
echo ""
echo "调整低秩维度："
echo "  --ss_lora_rank 8   (更大容量，更多参数)"
echo "  --ss_lora_rank 2   (更小容量，更少参数)"
echo "========================================"
