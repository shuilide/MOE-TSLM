"""
TimeMoE: Dynamic Routing Mixture-of-Experts for Time Series
===========================================================
方向一：将静态平行分支改为动态路由的混合专家机制。

Router 学习判断：
  - 长周期/平稳趋势 Patch → Mamba（专家A）
  - 突变/复杂模式 Patch → GPT（专家B）

实现稀疏激活，仅计算被选中专家的前向传播。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Router(nn.Module):
    """
    MoE 路由器：输入 Patch 特征，输出路由概率。

    设计思路：
    - 使用轻量 MLP 将每个 token 映射到专家概率分布
    - 支持 top-k 稀疏激活
    - 输出路由权重用于可视化和负载均衡
    """

    def __init__(self, d_model: int, num_experts: int = 2, top_k: int = 1,
                 hidden_dim: int = None):
        """
        Args:
            d_model: 输入特征维度
            num_experts: 专家数量（默认2：Mamba + GPT）
            top_k: 每个 token 激活的专家数
            hidden_dim: 路由器隐层维度（默认 d_model // 4）
        """
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k

        if hidden_dim is None:
            hidden_dim = max(d_model // 4, 16)

        self.router = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_experts),
        )

        # 路由权重存储（用于可视化）
        self.last_probs = None
        self.last_indices = None

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, N, D] - Patch 特征序列

        Returns:
            routing_weights: [B, N, num_experts] - 归一化路由权重（top-k 稀疏）
            expert_mask: [B, N, num_experts] - 二值掩码（被选中=1）
        """
        B, N, D = x.shape

        # 计算路由 logits 和概率
        logits = self.router(x)  # [B, N, num_experts]
        probs = F.softmax(logits, dim=-1)

        # Top-k 选择
        if self.top_k < self.num_experts:
            top_k_probs, top_k_indices = torch.topk(probs, self.top_k, dim=-1)

            # 创建稀疏掩码
            expert_mask = torch.zeros_like(probs).scatter_(
                -1, top_k_indices, 1.0
            )

            # 重新归一化 top-k 权重
            routing_weights = probs * expert_mask
            routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-8)
        else:
            routing_weights = probs
            expert_mask = torch.ones_like(probs)

        # 保存用于可视化
        self.last_probs = probs.detach()
        self.last_indices = torch.argmax(probs, dim=-1).detach()

        return routing_weights, expert_mask

    def get_routing_stats(self):
        """获取路由统计信息（用于可视化和分析）"""
        if self.last_probs is None:
            return None

        stats = {
            'probs': self.last_probs,          # [B, N, num_experts]
            'hard_assignments': self.last_indices,  # [B, N]
            'expert_usage': torch.bincount(     # 每个专家处理的 token 数
                self.last_indices.flatten(),
                minlength=self.num_experts
            ).float() / self.last_indices.numel(),
        }
        return stats


class TimeMoELayer(nn.Module):
    """
    TimeMoE 层：将 ParallelMambaAdapter 升级为动态路由版本。

    相比静态门控（gate * Mamba + GPT），TimeMoE 的 Router 会为每个 token
    动态选择专家，实现自适应的模式匹配。

    架构:
        Input [B, N, D]
          ├─ Router → routing_weights [B, N, 2]
          ├─ GPT Layer (冻结) → gpt_out [B, N, D]
          └─ Mamba Block (可训练) → mamba_out [B, N, D]
        Output = w_gpt * gpt_out + w_mamba * mamba_out
    """

    def __init__(self, gpt_layer, d_model: int, mamba_block,
                 top_k: int = 1):
        super().__init__()
        self.gpt_layer = gpt_layer  # 冻结的 GPT 层
        self.mamba = mamba_block    # Mamba 专家
        self.router = Router(d_model, num_experts=2, top_k=top_k)
        self.mamba_ln = nn.LayerNorm(d_model)

        # 负载均衡损失系数
        self.load_balance_lambda = 0.01

    def forward(self, hidden_states, *args, **kwargs):
        """
        Args:
            hidden_states: [B, N, D]

        Returns:
            (output, None) 保持与 GPT2 层接口兼容
        """
        B, N, D = hidden_states.shape

        # 1. 路由决策
        routing_weights, expert_mask = self.router(hidden_states)
        # routing_weights: [B, N, 2], dim=-1: [mamba_weight, gpt_weight]

        # 2. 专家计算
        # GPT 专家（冻结）
        with torch.no_grad():
            gpt_out = self.gpt_layer(hidden_states, *args, **kwargs)[0]

        # Mamba 专家（可训练）
        mamba_out = self.mamba(self.mamba_ln(hidden_states))
        if isinstance(mamba_out, tuple):
            mamba_out = mamba_out[0]

        # 3. 稀疏融合：每个 token 只使用被选专家的输出
        w_mamba = routing_weights[:, :, 0:1]  # [B, N, 1]
        w_gpt = routing_weights[:, :, 1:2]    # [B, N, 1]

        output = w_gpt * gpt_out + w_mamba * mamba_out

        return (output, None)

    def get_routing_weights(self):
        """获取路由权重矩阵（用于可视化）"""
        return self.router.get_routing_stats()

    def get_load_balance_loss(self):
        """计算负载均衡损失（鼓励 Router 均匀分配 token）"""
        stats = self.router.get_routing_stats()
        if stats is None:
            return 0.0

        usage = stats['expert_usage']  # [num_experts]
        num_experts = len(usage)
        target = 1.0 / num_experts
        loss = ((usage - target) ** 2).sum()
        return self.load_balance_lambda * loss
