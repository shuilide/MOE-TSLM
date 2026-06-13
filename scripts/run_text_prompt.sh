#!/bin/bash
# ==============================================
# 方向四：Text-Temporal - 文本 Prompt 增强版（14数据集批量训练）
# ==============================================
# 增强功能：
#   1. 丰富的时序特征（偏度、峰度、过零率、熵、突变点）
#   2. 多粒度描述（全局趋势 + 局部片段 + 统计数值）
#   3. 学习型软 Prompt（4 个可学习 token，并行于文本 Prompt）
#   4. 跨模态对比对齐（cosine similarity 正则化）
#   5. 领域感知前缀（自动识别数据集类型）

export CUDA_VISIBLE_DEVICES=5
DATA_DIR="./datasets"

# 14个数据集列表
DATASETS=(
    "CharacterTrajectories"
    "Cricket"
    "Epilepsy"
    "ERing"
    "FingerMovements"
    "Libras"
    "NATOPS"
    "PhonemeSpectra"
    "RacketSports"
    "LSST"
    "DuckDuckGeese"
)

echo "========================================"
echo "开始 TextPrompt 批量训练测评（14个数据集）"
echo "========================================"
echo ""

TOTAL=${#DATASETS[@]}
COUNT=3

for DATASET in "${DATASETS[@]}"; do
    COUNT=$((COUNT + 1))
    echo "----------------------------------------"
    echo "[$COUNT/$TOTAL] 正在处理: $DATASET"
    echo "----------------------------------------"
    
    python -u src/main.py \
        --output_dir ./output/TextPrompt/ \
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
        --use_text_prompt \
        --name ${DATASET}_TextPrompt \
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
echo "文本描述示例（增强版）："
echo "  [领域前缀] In sports motion analysis,"
echo "  [全局] The signal exhibits a slightly upward trend, is moderately periodic and highly volatile,"
echo "  [局部] In the third quarter, energy peaks; the late region shows the most abrupt changes."
echo "  [数值] Stats: mean=0.32, std=0.87, max=2.45, min=-1.21."
echo ""
echo "  + 4 soft prompt tokens + 30 text tokens = 34 total prompt tokens"
echo "========================================"
