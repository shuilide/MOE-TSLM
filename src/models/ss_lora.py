"""
SS-LoRA: State-Space Low-Rank Adaptation for Frozen GPT Attention
===================================================================
方向三：将 Mamba 思想注入冻结的 GPT 注意力权重中。

在 GPT 的 Q、K、V 投影层上旁路相加轻量级 SSM 模块：
  - 参数量远小于完整 MambaBlock（目标：减少 50% 以上）
  - 保持 RNN/SSM 的因果记忆特性融入 Attention 投影
  - 低秩设计：down_proj → SSM → up_proj
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SimpleSSM(nn.Module):
    """
    轻量级 State-Space Model 核心。

    极简 SSM 实现，参数量远小于完整 MambaBlock：
    - 无输入投影扩展（expand=1）
    - 无因果卷积
    - 无门控机制
    - 仅保留核心的状态空间递归
    """

    def __init__(self, d_model: int, d_state: int = 16):
        """
        Args:
            d_model: 特征维度（低秩空间的维度）
            d_state: 状态空间维度
        """
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # 输入 → B, C 投影
        self.x_proj = nn.Linear(d_model, d_state * 2, bias=False)

        # delta 投影
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -0.01, 0.01)
        dt_init = torch.exp(torch.rand(d_model) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(torch.log(dt_init))

        # 状态转移矩阵 A（对数参数化，固定）
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A), requires_grad=False)

        # 跳跃连接 D
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, L, D] 低秩空间的特征序列

        Returns:
            y: [B, L, D] SSM 处理后的序列
        """
        B, L, D = x.shape
        N = self.d_state

        # 投影 B 和 C
        x_dbl = self.x_proj(x)  # [B, L, 2*N]
        B_ssm, C_ssm = x_dbl.chunk(2, dim=-1)  # [B, L, N], [B, L, N]

        # delta 计算
        delta = F.softplus(self.dt_proj(x))  # [B, L, D]

        # 状态转移矩阵
        A = -torch.exp(self.A_log.float())  # [D, N]

        # 选择性扫描（循环实现以保证梯度正确性）
        y = x.new_empty(B, L, D)
        h = x.new_zeros(B, D, N)

        for t in range(L):
            delta_t = delta[:, t, :].unsqueeze(-1)    # [B, D, 1]
            B_t = B_ssm[:, t, :].unsqueeze(1)         # [B, 1, N]
            x_t = x[:, t, :].unsqueeze(-1)            # [B, D, 1]
            C_t = C_ssm[:, t, :]                      # [B, N]

            dA = torch.exp(delta_t * A)               # [B, D, N]
            dBx = delta_t * B_t * x_t                 # [B, D, N]

            h = dA * h + dBx
            y[:, t] = torch.einsum('bdn,bn->bd', h, C_t)

        # 跳跃连接
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)

        return y


class SSLoRALinear(nn.Module):
    """
    SS-LoRA 线性层：在冻结的线性投影旁路添加低秩 SSM。

    结构:
        y = frozen_linear(x) + lora_alpha * SSLoRA(x)

    SSLoRA 路径:
        x → down_proj(d_model→rank) → SimpleSSM → up_proj(rank→d_model) → y
    """

    def __init__(self, frozen_linear: nn.Module, rank: int = 4,
                 lora_alpha: float = 1.0, d_state: int = 16):
        """
        Args:
            frozen_linear: 冻结的原始线性层
            rank: 低秩维度
            lora_alpha: LoRA 缩放因子
            d_state: SSM 状态维度
        """
        super().__init__()

        out_dim = frozen_linear.out_features
        in_dim = frozen_linear.in_features

        self.frozen_linear = frozen_linear
        self.rank = rank
        self.lora_alpha = lora_alpha

        # 低秩投影
        self.down_proj = nn.Linear(in_dim, rank, bias=False)
        self.up_proj = nn.Linear(rank, out_dim, bias=False)

        # 轻量级 SSM（在低秩空间运行）
        self.ssm = SimpleSSM(d_model=rank, d_state=d_state)

        # 初始化
        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, L, D_in]

        Returns:
            y: [B, L, D_out]
        """
        # 冻结路径
        with torch.no_grad():
            frozen_out = self.frozen_linear(x)

        # SS-LoRA 路径
        x_down = self.down_proj(x)          # [B, L, rank]
        x_ssm = self.ssm(x_down)            # [B, L, rank] - SSM 处理
        lora_out = self.up_proj(x_ssm)      # [B, L, D_out]

        # 融合
        output = frozen_out + self.lora_alpha * lora_out

        return output

    @property
    def weight(self):
        return self.frozen_linear.weight

    @property
    def bias(self):
        return self.frozen_linear.bias


class SSLoRAModule(nn.Module):
    """
    SS-LoRA 完整模块：为 GPT2 Attention 注入 SSM 特性。

    处理 GPT2 的 c_attn（QKV 联合投影）：
    - 将 c_attn 拆分为 Q、K、V 三个逻辑投影
    - 分别为每个投影应用 SSLoRALinear
    """

    def __init__(self, d_model: int, n_head: int, rank: int = 4,
                 d_state: int = 16, lora_alpha: float = 1.0):
        """
        Args:
            d_model: GPT2 隐层维度（768）
            n_head: 注意力头数（12）
            rank: SS-LoRA 低秩维度
            d_state: SSM 状态维度
            lora_alpha: LoRA 缩放因子
        """
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        # 为 Q、K、V 各创建独立的 SS-LoRA 旁路
        self.q_lora = nn.Sequential(
            nn.Linear(d_model, rank, bias=False),
            SimpleSSM(d_model=rank, d_state=d_state),
            nn.Linear(rank, d_model, bias=False),
        )

        self.k_lora = nn.Sequential(
            nn.Linear(d_model, rank, bias=False),
            SimpleSSM(d_model=rank, d_state=d_state),
            nn.Linear(rank, d_model, bias=False),
        )

        self.v_lora = nn.Sequential(
            nn.Linear(d_model, rank, bias=False),
            SimpleSSM(d_model=rank, d_state=d_state),
            nn.Linear(rank, d_model, bias=False),
        )

        self.lora_alpha = lora_alpha

        # 初始化 up_proj 为零
        for lora_seq in [self.q_lora, self.k_lora, self.v_lora]:
            nn.init.zeros_(lora_seq[-1].weight)

    def forward(self, hidden_states: torch.Tensor):
        """
        计算 Q、K、V 的 SS-LoRA 修正项。

        Args:
            hidden_states: [B, L, d_model]

        Returns:
            q_delta, k_delta, v_delta: 各 [B, L, d_model]
        """
        q_delta = self.lora_alpha * self.q_lora(hidden_states)
        k_delta = self.lora_alpha * self.k_lora(hidden_states)
        v_delta = self.lora_alpha * self.v_lora(hidden_states)

        return q_delta, k_delta, v_delta

    def get_num_parameters(self):
        """计算 SS-LoRA 参数总量"""
        return sum(p.numel() for p in self.parameters())


def apply_ss_lora_to_gpt2(gpt2_model, rank: int = 4, d_state: int = 16,
                          lora_alpha: float = 1.0):
    """
    将 SS-LoRA 注入 GPT2 模型的每一层 Attention。

    修改方式：
    - 在每层的 c_attn 输出后添加 SS-LoRA 修正
    - 不修改原始权重
    - 存储 SS-LoRA 模块引用用于训练

    Args:
        gpt2_model: GPT2Model 实例
        rank: 低秩维度
        d_state: SSM 状态维度
        lora_alpha: LoRA 缩放因子

    Returns:
        ss_lora_modules: nn.ModuleList 包含所有 SS-LoRA 模块
    """
    d_model = gpt2_model.config.n_embd
    n_head = gpt2_model.config.n_head

    ss_lora_modules = nn.ModuleList()

    for layer_idx, layer in enumerate(gpt2_model.h):
        ss_lora = SSLoRAModule(
            d_model=d_model,
            n_head=n_head,
            rank=rank,
            d_state=d_state,
            lora_alpha=lora_alpha,
        )

        # 存储引用到 GPT2 层
        layer.ss_lora = ss_lora
        ss_lora_modules.append(ss_lora)

    return ss_lora_modules
