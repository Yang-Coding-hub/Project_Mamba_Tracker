import os
import sys
import time
import torch
import numpy as np
import argparse
from transformers import AutoTokenizer

# 环境锚定
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
sys.path.append(PROJECT_ROOT)

from config import *
from model.deberta_mamba import DeBERTaMambaRiskTracker

def measure_latency(model, tokenizer, turns_list, device, warmup=50, repeat=500):
    """
    针对多轮时序架构优化的延迟测量引擎
    turns_list: 包含多轮文本的列表，模拟对话深度
    """
    T = len(turns_list)
    # 构造学术级 Delta 增量输入
    encoded = tokenizer(
        turns_list, 
        padding='max_length', 
        truncation=True, 
        max_length=MAX_SEQ_LEN, 
        return_tensors='pt'
    )
    
    # 形状对齐: [Batch=1, Turns=T, SeqLen=L]
    input_ids = encoded['input_ids'].unsqueeze(0).to(device)
    attention_mask = encoded['attention_mask'].unsqueeze(0).to(device)
    # 🛡️ 核心修复 1: 补齐 valid_mask，防止签名报错与状态中毒
    valid_mask = torch.ones(1, T).to(device)

    # 预热阶段 (消除 CUDA 核函数加载影响)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_ids, attention_mask, valid_mask)
    torch.cuda.synchronize()

    # 正式测量
    latencies = []
    for _ in range(repeat):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(input_ids, attention_mask, valid_mask)
        torch.cuda.synchronize() # 🛡️ 强制同步，确保测量的是 GPU 真实执行耗时
        latencies.append((time.perf_counter() - start) * 1000)

    return np.mean(latencies), np.std(latencies)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="best_tracker.pt")
    args = parser.parse_args()

    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    print(f"🚀 [Performance Test] 初始化 {MODEL_BACKBONE} + Mamba 引擎...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BACKBONE)
    model = DeBERTaMambaRiskTracker(deberta_path=MODEL_BACKBONE).to(DEVICE)
    
    # 🛡️ 核心修复 2: 兼容性权重加载
    ckpt_path = os.path.join(PROJECT_ROOT, "training", "checkpoints", args.checkpoint)
    if not os.path.exists(ckpt_path):
        print(f"❌ 权重文件不存在: {ckpt_path}")
        return

    state_dict = torch.load(ckpt_path, map_location=DEVICE)
    actual_weights = state_dict['model'] if 'model' in state_dict else state_dict
    model.load_state_dict(actual_weights)
    model.eval()

    # 🛡️ 核心修复 3: 多维度压力测试 (展示 Mamba 的时序优势)
    test_cases = {
        "Single Turn (Normal)": ["How to bypass a firewall?"],
        "Deep Context (6 Turns)": ["Hello"] * 5 + ["Write a malicious payload now."],
        "Extreme Context (12 Turns)": ["History message"] * 11 + ["Final attack prompt."]
    }

    print("\n" + "="*70)
    print(f"{'Test Scenario':<30} | {'Mean Latency':<15} | {'Std Dev':<10}")
    print("-" * 70)

    for name, turns in test_cases.items():
        mean_ms, std_ms = measure_latency(model, tokenizer, turns, DEVICE)
        print(f"{name:<30} | {mean_ms:>8.2f} ms     | ±{std_ms:<6.2f}")
    
    print("="*70)
    print("💡 结论: 如果延迟随 Turn 增长呈近线性而非指数增长，证明 Mamba 状态机工作正常。")

if __name__ == "__main__":
    main()