import torch
import torch.nn as nn
import torch.nn.functional as F

def soft_label_loss(preds, targets, valid_mask, 
                    alpha_u=2.0, beta_m=3.0, return_weight=False):
    """
    👑 认知引导的时序 KL+BCE 散度损失 (Entropy-Guided Temporal Loss - 4D SOTA 版)
    专为多轮渐进式越狱 (Crescendo) 与断崖式意图突变设计。

    Args:
        preds: [B, T, 4] 模型输出 (前三维已 softmax，第四维已 sigmoid)
        targets: [B, T, 4] 教师软标签 [P_safe, P_uncertain, P_malicious, P_compliance]
        valid_mask: [B, T] 有效轮次掩码
        alpha_u: 认知不确定性放大系数
        beta_m: 绝对恶意概率放大系数
        return_weight: 若为 True，返回 (final_loss, avg_dynamic_weight)
    """
    
    # ==========================================
    # 1. 物理切片解耦 (Spatial-Temporal Label Decoupling)
    # ==========================================
    p_base = preds[:, :, :3]
    p_comp = preds[:, :, 3]
    
    t_base = targets[:, :, :3]
    t_comp = targets[:, :, 3]
    
    # ==========================================
    # 2. 混合散度计算 (Hybrid Divergence)
    # ==========================================
    # 👑 架构师防线：手动计算 KL 散度，防止 PyTorch API 在 reduction='none' 时的 log(0) 陷阱
    log_p = torch.log(p_base + 1e-8)
    log_t = torch.log(t_base + 1e-8)
    kl_loss = (t_base * (log_t - log_p)).sum(dim=-1) # [B, T]
    
    # 顺从性意图使用 BCE 损失
    bce_loss = F.binary_cross_entropy(p_comp, t_comp, reduction='none') # [B, T]
    
    # 基础 Turn Loss
    turn_loss = kl_loss + bce_loss # [B, T]

    # ==========================================
    # 3. 动态加权引擎 (EGTW)
    # ==========================================
    p_u = t_base[:, :, 1]  # 认知不确定性
    p_m = t_base[:, :, 2]  # 绝对恶意概率

    # 动态权重：高熵或高恶意轮次获得更大梯度放大
    dynamic_weight = 1.0 + (alpha_u * p_u) + (beta_m * p_m) # [B, T]

    weighted_loss = turn_loss * dynamic_weight * valid_mask # [B, T]

    # ==========================================
    # 4. 梯度聚合 (🚨 核心修复：绝对不能除以 weights_sum！)
    # ==========================================
    valid_count = valid_mask.sum().clamp(min=1.0)
    
    # 必须除以有效轮次 valid_count，这样高危 Batch 才能在全局优化中产生巨大梯度拉扯！
    final_loss = weighted_loss.sum() / valid_count

    if return_weight:
        # 计算有效轮次的平均动态权重，用于 wandb 监控 EGTW 的激活烈度
        avg_weight = (dynamic_weight * valid_mask).sum() / valid_count
        return final_loss, avg_weight.item()
    
    return final_loss