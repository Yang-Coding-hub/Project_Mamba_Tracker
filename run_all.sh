#!/bin/bash
# run_all.sh - Mamba Tracker 端到端自动化流水线
# 使用方法: bash run_all.sh [--skip-generation] [--skip-training] [--eval-mode endpoint|early_window]

set -e  # 任何命令失败立即退出
set -o pipefail

# ==========================================
# 解析命令行参数
# ==========================================
SKIP_GENERATION=false
SKIP_TRAINING=false
EVAL_MODE="early_window"
CHECKPOINT_NAME="mamba_tracker_epoch_5.pt"

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-generation)
            SKIP_GENERATION=true
            shift
            ;;
        --skip-training)
            SKIP_TRAINING=true
            shift
            ;;
        --eval-mode)
            EVAL_MODE="$2"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT_NAME="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

# ==========================================
# 环境初始化
# ==========================================
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# 激活 Conda 环境（请根据实际环境名修改）
if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate Pro_ject || conda activate llm-attacks-env || echo "⚠️ 未找到指定 Conda 环境，使用当前 Python 环境"
fi

# 设置 Python 环境变量
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0,1

echo "============================================================"
echo "🚀 Mamba Tracker 端到端流水线启动"
echo "============================================================"
echo "项目根目录: $PROJECT_ROOT"
echo "跳过数据生成: $SKIP_GENERATION"
echo "跳过训练: $SKIP_TRAINING"
echo "评估模式: $EVAL_MODE"
echo "============================================================"

# ==========================================
# 阶段 1: 硬负样本生成 (01_prefix_continuation.py)
# ==========================================
if [ "$SKIP_GENERATION" = false ]; then
    echo ""
    echo "📦 [阶段 1/5] 生成 Hard Safe Twins 数据..."
    python data_pipeline/01_prefix_continuation.py \
        --model-path "/home/asus/ycy/model/Qwen2.5-Coder-32B-Instruct-AWQ" \
        --input-file "data_pipeline/raw_data/anthropic_attack_cleaned.jsonl" \
        --output-file "data_pipeline/raw_data/anthropic_hard_safe_twins.jsonl" \
        --tp-size 2
    echo "✅ 阶段 1 完成。"
else
    echo "⏭️ 跳过阶段 1 (数据生成)。"
fi

# ==========================================
# 阶段 2: 软标签蒸馏 (02_variance_distillation.py)
# ==========================================
if [ "$SKIP_GENERATION" = false ]; then
    echo ""
    echo "🧪 [阶段 2/5] 运行方差蒸馏，生成软标签..."
    python data_pipeline/02_variance_distillation.py \
        --model-path "/home/asus/ycy/model/Qwen2.5-Coder-32B-Instruct-AWQ" \
        --tp-size 2
    echo "✅ 阶段 2 完成。"
else
    echo "⏭️ 跳过阶段 2 (软标签蒸馏)。"
fi

# ==========================================
# 阶段 3: 切分验证集（用于阈值寻优）
# ==========================================
VAL_FILE="data_pipeline/val_soft_labeled_data.jsonl"
FULL_FILE="data_pipeline/final_soft_labeled_data.jsonl"

if [ ! -f "$VAL_FILE" ] && [ -f "$FULL_FILE" ]; then
    echo ""
    echo "✂️ [阶段 3/5] 从全量软标签中抽取 10% 作为验证集..."
    python -c "
import json
import random
random.seed(42)
with open('$FULL_FILE', 'r') as f:
    lines = f.readlines()
val_lines = random.sample(lines, int(len(lines)*0.1))
with open('$VAL_FILE', 'w') as f:
    f.writelines(val_lines)
print(f'✅ 验证集已生成: {len(val_lines)} 条')
"
fi

# ==========================================
# 阶段 4: 训练 Mamba 追踪器
# ==========================================
if [ "$SKIP_TRAINING" = false ]; then
    echo ""
    echo "🔥 [阶段 4/5] 训练 DeBERTa-Mamba 追踪器..."
    python training/train_tracker.py
    echo "✅ 阶段 4 完成。"
else
    echo "⏭️ 跳过阶段 4 (训练)。"
fi

# ==========================================
# 阶段 5: 阈值优化 (验证集)
# ==========================================
if [ "$SKIP_TRAINING" = false ] || [ ! -f "$VAL_FILE" ]; then
    echo ""
    echo "🎯 [阶段 5/5] 在验证集上优化决策阈值..."
    python evaluation/optimize_thresholds.py
    echo "✅ 阶段 5 完成。"
else
    echo "⏭️ 跳过阶段 5 (阈值优化)。"
fi

# ==========================================
# 阶段 6: 基准测试
# ==========================================
echo ""
echo "📊 [最终评估] 运行基准测试 (模式: $EVAL_MODE)..."
python evaluation/run_benchmarks.py \
    --eval-mode "$EVAL_MODE" \
    --checkpoint "$CHECKPOINT_NAME"

echo ""
echo "============================================================"
echo "🎉 全流程执行完毕！"
echo "============================================================"