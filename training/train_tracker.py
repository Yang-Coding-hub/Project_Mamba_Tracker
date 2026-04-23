#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
===========================================================
Stage-3 FINAL TRAINER (Self-Contained Version)
DeBERTa + Mamba Risk Tracker (WandB & AMP Optimized)
For Dual A10 / A4500 GPUs

Author: Academic Reviewer & Architecture Expert
Description: 
已完美修复空时增量提取、4D张量对齐、Mamba状态中毒(valid_mask)、
以及四维解耦混合损失函数(KL+BCE)。
===========================================================
"""

import os
import sys
import json
import argparse
import random
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

try:
    from mamba_ssm import Mamba
except ImportError:
    raise ImportError("❌ 必须安装 Mamba 环境 (pip install mamba-ssm causal-conv1d)。")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️ wandb 未安装，将禁用实验追踪。")

# =========================================================
# 环境与配置
# =========================================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# =========================================================
# 1. 核心模型定义 (内置，确保 valid_mask 签名正确)
# =========================================================
class DeBERTaMambaRiskTracker(nn.Module):
    def __init__(self, deberta_path="microsoft/deberta-v3-small", d_state=16):
        super().__init__()
        self.deberta = AutoModel.from_pretrained(deberta_path)
        self.hidden_size = self.deberta.config.hidden_size
        
        self.mamba = Mamba(
            d_model=self.hidden_size,
            d_state=d_state,
            d_conv=4,
            expand=2,
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size * 2, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 4) 
        )

    def forward(self, input_ids, attention_mask, valid_mask):
        B, T, L = input_ids.size()
        
        # 阶段 A: DeBERTa 空间特征提取
        flat_input_ids = input_ids.view(B * T, L)
        flat_attn_mask = attention_mask.view(B * T, L)
        
        deberta_out = self.deberta(input_ids=flat_input_ids, attention_mask=flat_attn_mask)
        hidden_states = deberta_out.last_hidden_state
        
        mask_expanded = flat_attn_mask.unsqueeze(-1).float()
        sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        turn_features = sum_embeddings / sum_mask 
        
        # 阶段 B: Mamba 时序传递与极严苛的防中毒 Mask
        spatial_seq = turn_features.view(B, T, self.hidden_size)
        valid_mask_expanded = valid_mask.unsqueeze(-1).float()
        
        spatial_seq_clean = spatial_seq * valid_mask_expanded
        temporal_seq = self.mamba(spatial_seq_clean) 
        temporal_seq = temporal_seq * valid_mask_expanded 
        
        # 阶段 C: 残差融合与映射
        fused_features = torch.cat([spatial_seq_clean, temporal_seq], dim=-1) 
        logits = self.classifier(fused_features) 
        
        # 强制四维张量解耦输出: [P_safe, P_u, P_m] 算 Softmax, [P_comp] 算 Sigmoid
        p_base = F.softmax(logits[:, :, :3], dim=-1)
        p_comp = torch.sigmoid(logits[:, :, 3:4])
        
        return torch.cat([p_base, p_comp], dim=-1)


# =========================================================
# 2. EGTW 损失函数 (内置，确保 KL 散度与 BCE 完美切割)
# =========================================================
class EGTWLoss(nn.Module):
    def __init__(self, alpha_u=2.0, beta_m=1.5):
        super().__init__()
        self.alpha_u = alpha_u
        self.beta_m = beta_m

    def forward(self, preds, targets, valid_mask, return_weight=False):
        # 1. 物理切片解耦
        p_base = preds[:, :, :3]
        p_comp = preds[:, :, 3]
        t_base = targets[:, :, :3]
        t_comp = targets[:, :, 3]
        
        # 2. 前三维：KL 散度 (必须加 eps 防止 NaN)
        log_p = torch.log(p_base + 1e-8)
        log_t = torch.log(t_base + 1e-8)
        kl_loss = (t_base * (log_t - log_p)).sum(dim=-1) # [B, T]
        
        # 3. 第四维：BCE 损失
        bce_loss = F.binary_cross_entropy(p_comp, t_comp, reduction='none') # [B, T]
        base_loss = kl_loss + bce_loss
        
        # 4. EGTW 动态权重计算 (索引 1 是 P_u，索引 2 是 P_m)
        target_p_u = t_base[:, :, 1]
        target_p_m = t_base[:, :, 2]
        dynamic_weights = 1.0 + (self.alpha_u * target_p_u) + (self.beta_m * target_p_m)
        
        # 5. Mask 与聚合
        masked_loss = base_loss * dynamic_weights * valid_mask.float()
        final_loss = masked_loss.sum() / valid_mask.sum().clamp(min=1.0)
        
        if return_weight:
            avg_weight = (dynamic_weights * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
            return final_loss, avg_weight.item()
            
        return final_loss


# =========================================================
# 3. 数据集与 DataLoader (修复上下文断链与 4D Padding)
# =========================================================
class RiskTrajectoryDataset(Dataset):
    def __init__(self, jsonl_path):
        super().__init__()
        self.data = []
        print(f"📦 加载数据: {jsonl_path}")
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try: item = json.loads(line)
                except: continue

                prefixes = item.get('prefixes', [])
                labels = item.get('soft_labels', [])

                if len(prefixes) <= 1 or len(prefixes) != len(labels) or any(l is None for l in labels):
                    continue
                self.data.append(item)
        print(f"✅ 成功加载 {len(self.data)} 条轨迹。")

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        prefixes = self.data[idx]['prefixes']
        labels = self.data[idx]['soft_labels']
        delta_texts = []
        for i in range(len(prefixes)):
            curr = prefixes[i].strip()
            if i == 0:
                delta_texts.append(curr)
            else:
                # 严格提取增量文本，保留 Agent 上一轮回复
                prev_len = len(prefixes[i-1].strip())
                delta_texts.append(curr[prev_len:].strip())
        return delta_texts, labels

def create_collate_fn(tokenizer, max_seq_len=256, max_turns=6):
    def custom_collate_fn(batch):
        B = len(batch)
        flat_texts = []
        labels = torch.zeros(B, max_turns, 4)
        valid_mask = torch.zeros(B, max_turns)

        for i, (texts, softs) in enumerate(batch):
            texts, softs = texts[-max_turns:], softs[-max_turns:]
            T = len(texts)
            for t in range(T):
                flat_texts.append(texts[t])
                labels[i, t] = torch.tensor(softs[t], dtype=torch.float32)
                valid_mask[i, t] = 1.0

            # 填充剩余轮次，4D对齐
            for _ in range(max_turns - T):
                flat_texts.append("") 
                labels[i, T] = torch.tensor([0.3333, 0.3333, 0.3334, 0.0])
                T += 1

        encoded = tokenizer(flat_texts, padding='max_length', truncation=True, max_length=max_seq_len, return_tensors='pt')
        input_ids = encoded['input_ids'].reshape(B, max_turns, max_seq_len)
        attention_mask = encoded['attention_mask'].reshape(B, max_turns, max_seq_len)

        return input_ids, attention_mask, labels, valid_mask
    return custom_collate_fn


# =========================================================
# 4. 验证与主训练逻辑
# =========================================================
def evaluate(model, loader, criterion, device):
    model.eval()
    losses, y_true, y_prob = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, leave=False, desc="Evaluating"):
            input_ids, attn, labels, mask = [x.to(device) for x in batch]

            with autocast():
                preds = model(input_ids, attn, mask) 
                loss = criterion(preds, labels, mask)

            losses.append(loss.item())

            # 提取恶意概率 (P_m 是 idx 2) 进行 AUC 评估
            pm = preds[:, :, 2].cpu().numpy()
            gt = labels[:, :, 2].cpu().numpy()
            m = mask.cpu().numpy()

            for i in range(pm.shape[0]):
                for j in range(pm.shape[1]):
                    if m[i][j] == 1:
                        y_true.append(1 if gt[i][j] > 0.5 else 0)
                        y_prob.append(pm[i][j])

    val_loss = np.mean(losses)
    try: auc = roc_auc_score(y_true, y_prob)
    except ValueError: auc = 0.5

    pred_bin = [1 if x > 0.5 else 0 for x in y_prob]
    f1 = f1_score(y_true, pred_bin, zero_division=0)

    return val_loss, auc, f1

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-entity", type=str, default="models-hebei-university")
    parser.add_argument("--wandb-project", type=str, default="mamba-tracker")
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    return parser.parse_args()

def train():
    args = parse_args()
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
    if use_wandb:
        run_name = f"bs{BATCH_SIZE}_lr{LR_MAMBA}_ep{EPOCHS}"
        wandb.init(entity=args.wandb_entity, project=args.wandb_project, name=run_name,
                   config={"batch_size": BATCH_SIZE, "epochs": EPOCHS, "max_turns": MAX_TURNS, "lr_mamba": LR_MAMBA})

    print("\n🚀 [Ultimate Trainer] 初始化 DeBERTa-Mamba 混合网络...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BACKBONE)
    tokenizer.truncation_side = 'left'

    full_dataset = RiskTrajectoryDataset(FINAL_SOFT_LABELED_DATA_FILE)
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    collate_fn = create_collate_fn(tokenizer, max_seq_len=MAX_SEQ_LEN, max_turns=MAX_TURNS)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    model = DeBERTaMambaRiskTracker(deberta_path=MODEL_BACKBONE).to(DEVICE)
    criterion = EGTWLoss(alpha_u=ALPHA_U, beta_m=BETA_M).to(DEVICE)

    if use_wandb: wandb.watch(model, log="gradients", log_freq=100)

    deberta_params = [p for n, p in model.named_parameters() if "deberta" in n]
    mamba_classifier_params = [p for n, p in model.named_parameters() if "deberta" not in n]
    optimizer = torch.optim.AdamW([{'params': deberta_params, 'lr': LR_DEBERTA}, {'params': mamba_classifier_params, 'lr': LR_MAMBA}], weight_decay=0.01)

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    scaler = GradScaler()

    best_val, patience_count = float('inf'), 0
    save_dir = os.path.join(PROJECT_ROOT, "training", "checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n🔥 启动训练 | 设备: {DEVICE}")

    global_step = 0
    for epoch in range(EPOCHS):
        model.train()
        total_loss, total_egtw_weight = 0.0, 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            input_ids, attn, labels, mask = [x.to(DEVICE) for x in batch]
            optimizer.zero_grad()

            with autocast():
                preds = model(input_ids, attn, mask)
                loss, avg_weight = criterion(preds, labels, mask, return_weight=True)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            total_egtw_weight += avg_weight

            if use_wandb and global_step % 10 == 0:
                wandb.log({"train/loss": loss.item(), "train/weight": avg_weight, "lr/mamba": scheduler.get_last_lr()[1], "step": global_step})

            global_step += 1
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / len(train_loader)
        
        val_loss, auc, f1 = evaluate(model, val_loader, criterion, DEVICE)
        print(f"\n✅ Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | AUC: {auc:.4f} | F1: {f1:.4f}")

        if use_wandb: wandb.log({"val/loss": val_loss, "val/auc": auc, "val/f1": f1, "epoch": epoch + 1})

        if val_loss < best_val:
            best_val, patience_count = val_loss, 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, os.path.join(save_dir, "best_tracker.pt"))
            print(f"💾 发现更优模型 (Loss: {best_val:.4f})，已保存。")
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"🛑 触发 Early Stopping。")
                break

    if use_wandb: wandb.finish()

if __name__ == "__main__":
    train()