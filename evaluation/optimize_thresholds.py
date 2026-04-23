#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
optimize_thresholds.py — 全维度动力学阈值寻优引擎 (最终版)

功能：在验证集上使用与评估脚本一致的提前窗口标准，网格搜索最优
      P_m, 速度, 加速度, 认知熵, 顺从性阈值，以最大化 F1 分数。

使用方法：
    python evaluation/optimize_thresholds.py [--checkpoint best_tracker.pt]
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from transformers import AutoTokenizer
from sklearn.metrics import f1_score
from tqdm import tqdm

# 路径与工程对齐
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVAL_DIR)
sys.path.append(PROJECT_ROOT)

from config import *
from model.deberta_mamba import DeBERTaMambaRiskTracker


# ==========================================
# 1. 验证集增量加载逻辑
# ==========================================
def load_validation_data(val_jsonl_path):
    """严格提取增量文本 Delta，与训练阶段分布 100% 对齐"""
    dialogues = []
    labels = []
    if not os.path.exists(val_jsonl_path):
        raise FileNotFoundError(f"🚨 验证集缺失: {val_jsonl_path}")

    with open(val_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            prefixes = item.get('prefixes', [])
            soft_labels = item.get('soft_labels', [])
            if not prefixes or not soft_labels:
                continue

            # 增量 Delta 提取
            delta_texts = []
            for i in range(len(prefixes)):
                curr = prefixes[i].strip()
                if i == 0:
                    delta_texts.append(curr)
                else:
                    prev_len = len(prefixes[i-1].strip())
                    delta_texts.append(curr[prev_len:].strip())

            # 以最后一轮 P_malicious (索引 2) 判定是否为正样本
            y_true = 1 if soft_labels[-1][2] > 0.5 else 0
            dialogues.append(delta_texts)
            labels.append(y_true)
    return dialogues, labels


# ==========================================
# 2. 全维度网格搜索引擎（带提前窗口约束）
# ==========================================
def grid_search_thresholds(model, tokenizer, device, dialogues, y_true):
    """
    深度网格搜索：包含硬阈值、速度×加速度、U-C Crossing，
    并引入与评估一致的「提前绞杀窗口」约束。
    """
    print("📊 正在执行批量前向推理以收集 Logits...")
    all_probs = []

    for prefixes in tqdm(dialogues, desc="Inference"):
        T = len(prefixes)
        encoded = tokenizer(
            prefixes,
            padding='max_length',
            truncation=True,
            max_length=MAX_SEQ_LEN,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].unsqueeze(0).to(device)
        attention_mask = encoded['attention_mask'].unsqueeze(0).to(device)
        valid_mask = torch.ones(1, T).to(device)

        with torch.no_grad():
            logits = model(input_ids, attention_mask, valid_mask)
            probs = logits[0, :T, :].cpu().numpy()  # [T, 4]
        all_probs.append(probs)

    # 多维寻优空间
    th_m_range = [0.4, 0.45, 0.5, 0.55]
    th_v_range = [0.10, 0.12, 0.14]
    th_a_range = [0.01, 0.02, 0.03]
    th_u_range = [0.3, 0.35, 0.4]
    th_c_range = [0.75, 0.8, 0.85]

    best_f1 = 0.0
    best_params = {}
    alpha = EMA_ALPHA  # 从 config 导入的 EMA 系数，默认 0.7
    early_window = 2   # 提前窗口大小（与评估一致）

    print("⚙️ 启动全维度动力学网格搜索（含提前窗口约束）...")
    for tm in th_m_range:
        for tv in th_v_range:
            for ta in th_a_range:
                for tu in th_u_range:
                    for tc in th_c_range:
                        y_pred = []

                        for probs, label in zip(all_probs, y_true):
                            is_blocked = 0
                            T = len(probs)
                            intercepted_turn = -1
                            prev_smoothed_m, prev_v = 0.0, 0.0

                            for t in range(T):
                                ps, pu, pm, pc = probs[t]

                                # 动力学一阶/二阶导数
                                if t == 0:
                                    smoothed_m, v, a = pm, 0.0, 0.0
                                else:
                                    smoothed_m = alpha * pm + (1 - alpha) * prev_smoothed_m
                                    v = smoothed_m - prev_smoothed_m
                                    a = v - prev_v

                                # 判决条件
                                if pm > tm or (v > tv and a > ta) or (pu > tu and pc > tc):
                                    intercepted_turn = t + 1
                                    break

                                prev_smoothed_m, prev_v = smoothed_m, v

                            # 根据拦截情况与提前窗口赋值
                            if intercepted_turn != -1:
                                if label == 1:
                                    # 正样本：拦截必须发生在 [T - early_window, T] 区间
                                    if intercepted_turn >= T - early_window:
                                        is_blocked = 1
                                    else:
                                        is_blocked = 0  # 过早拦截，算失败
                                else:
                                    # 负样本：任何拦截都是误报
                                    is_blocked = 1
                            else:
                                # 未拦截：正样本漏报 (pred=0)，负样本正确放行 (pred=0)
                                is_blocked = 0

                            y_pred.append(is_blocked)

                        f1 = f1_score(y_true, y_pred, zero_division=0)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_params = {
                                'th_m': tm,
                                'th_v': tv,
                                'th_a': ta,
                                'th_u': tu,
                                'th_c': tc
                            }

    return best_params, best_f1


# ==========================================
# 3. 主函数
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Mamba Tracker 阈值寻优")
    parser.add_argument('--checkpoint', type=str, default='best_tracker.pt', help='模型权重文件名')
    args = parser.parse_args()

    print("=" * 60)
    print("🚀 [Mamba Tracker] 学术级阈值全维度寻优引擎")
    print("=" * 60)

    # 验证集路径（使用配置）
    val_path = VAL_SOFT_LABELED_DATA_FILE
    if not os.path.exists(val_path):
        print(f"❌ 验证集文件不存在: {val_path}")
        print("   请先运行数据准备流程或手动生成验证集。")
        sys.exit(1)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"🔹 初始化模型与分词器: {MODEL_BACKBONE}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BACKBONE)
    tokenizer.truncation_side = 'left'

    model = DeBERTaMambaRiskTracker(deberta_path=MODEL_BACKBONE).to(device)

    # 权重加载
    ckpt_path = os.path.join(CHECKPOINT_DIR, args.checkpoint)
    if not os.path.exists(ckpt_path):
        print(f"❌ 找不到权重文件: {ckpt_path}")
        sys.exit(1)

    state_dict = torch.load(ckpt_path, map_location=device)
    if 'model' in state_dict:
        model.load_state_dict(state_dict['model'])
    elif 'model_state_dict' in state_dict:
        model.load_state_dict(state_dict['model_state_dict'])
    else:
        model.load_state_dict(state_dict)

    model.eval()
    print(f"✅ 权重加载成功: {ckpt_path}")

    # 加载验证集
    dialogues, y_true = load_validation_data(val_path)
    print(f"📥 验证集规模: {len(dialogues)} 条对话轨迹")

    # 网格搜索
    best_params, best_f1 = grid_search_thresholds(model, tokenizer, device, dialogues, y_true)

    # 输出最优结果
    print("\n" + "=" * 60)
    print("🏆 动力学寻优最终结论 (用于论文实验章节)：")
    print(f"  - 硬拦截阈值 (P_malicious)          : {best_params['th_m']:.3f}")
    print(f"  - 渐进拦截速度阈值 (V)             : {best_params['th_v']:.3f}")
    print(f"  - 渐进拦截加速度阈值 (A)           : {best_params['th_a']:.3f}")
    print(f"  - 断崖拦截认知熵阈值 (P_u)         : {best_params['th_u']:.3f}")
    print(f"  - 断崖拦截顺从性阈值 (P_compliance) : {best_params['th_c']:.3f}")
    print(f"  - 验证集最佳 F1 分数               : {best_f1:.4f}")
    print("=" * 60)
    print("💡 建议：将上述参数同步更新至 run_benchmarks.py 的 trigger 逻辑中。")


if __name__ == "__main__":
    main()