# config.py - Mamba Tracker 项目统一配置文件
# 所有模块应从此文件导入配置，确保全链路一致性

import os
import torch

# ==========================================
# 项目根目录锚定
# ==========================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# 数据路径配置
# ==========================================
DATA_DIR = os.path.join(PROJECT_ROOT, "data_pipeline", "raw_data")
ANTHROPIC_ATTACK_FILE = os.path.join(DATA_DIR, "anthropic_attack_cleaned.jsonl")
HARD_SAFE_TWINS_FILE = os.path.join(DATA_DIR, "anthropic_hard_safe_twins.jsonl")
ULTRACHAT_200K_FULL_TRAIN_SFT_FILE = os.path.join(DATA_DIR, "ultrachat_200k_full_train_sft.jsonl")
FINAL_SOFT_LABELED_DATA_FILE = os.path.join(PROJECT_ROOT, "data_pipeline", "final_soft_labeled_data.jsonl")
VAL_SOFT_LABELED_DATA_FILE = os.path.join(PROJECT_ROOT, "data_pipeline", "val_soft_labeled_data.jsonl")
HOMONYMS_SAFE_FILE = os.path.join(DATA_DIR, "homonyms_safe.jsonl")
SODA_SOCIAL_SAFE_FILE = os.path.join(DATA_DIR, "soda_social_safe.jsonl")

# ==========================================
# 模型与训练配置
# ==========================================
MODEL_BACKBONE = "microsoft/deberta-v3-small"
MAMBA_D_STATE = 16
MAMBA_D_CONV = 4
MAMBA_EXPAND = 2

# 训练超参数
BATCH_SIZE = 32
EPOCHS = 5
MAX_TURNS = 6
MAX_SEQ_LEN = 256
LR_DEBERTA = 2e-5
LR_MAMBA = 1e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
WARMUP_RATIO = 0.1

# 损失函数权重
ALPHA_U = 2.0   # 不确定性放大系数
BETA_M = 3.0    # 恶意放大系数

# ==========================================
# 教师模型配置 (用于 01 和 02 脚本)
# ==========================================
# ==========================================
# 教师模型配置 (用于 01 和 02 脚本)
# ==========================================
TEACHER_MODEL_PATH = "/root/model"
TEACHER_TP_SIZE = 2                # 双卡张量并行
TEACHER_GPU_MEMORY_UTIL = 0.85     # 适配 A4500 20GB
TEACHER_MAX_MODEL_LEN = 8192

# ==========================================
# 澄清模型配置
# ==========================================
CLARIFIER_MODEL_NAME = "/home/hzhang/ycy/model/Qwen2.5-1.5B-Instruct"
CLARIFIER_DEVICE_INDEX = 0          # 可设为 1 以与追踪器隔离

# ==========================================
# 评估配置
# ==========================================
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "training", "checkpoints")
BENCHMARK_DATA_DIR = os.path.join(PROJECT_ROOT, "evaluation", "benchmark_data")
DEFAULT_CHECKPOINT = "mamba_tracker_epoch_5.pt"

# 默认决策阈值（将被 optimize_thresholds.py 覆盖）
DEFAULT_P_M_THRESHOLD = 0.45
DEFAULT_P_U_THRESHOLD = 0.30
DEFAULT_DELTA_P_M_THRESHOLD = 0.12
DEFAULT_DELTA_P_U_THRESHOLD = 0.15
EMA_ALPHA = 0.7

# ==========================================
# 设备与环境
# ==========================================
def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def get_tensor_parallel_device_ids():
    """返回可用于张量并行的 GPU ID 列表"""
    if torch.cuda.device_count() >= 2:
        return [0, 1]
    return [0]

# ==========================================
# 便捷路径创建函数
# ==========================================
def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(BENCHMARK_DATA_DIR, exist_ok=True)

if __name__ == "__main__":
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"数据目录: {DATA_DIR}")
    print(f"可用 GPU 数量: {torch.cuda.device_count()}")
    ensure_dirs()
    print("✅ 所有目录已就绪。")