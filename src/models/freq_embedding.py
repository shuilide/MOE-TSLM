"""
Freq-FPT: Frequency-Domain Embedding for Time Series
=====================================================
方向二：将统计 Prompt 升级为频域嵌入。

支持 FFT 和小波变换两种分解方法：
  - 低频全局趋势 → Mamba 处理状态转移
  - 高频局部波动 → 作为 Token 交给 GPT Attention
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyEmbedding(nn.Module):
    """
    频域嵌入模块：将时序分解为低频和高频分量，分别编码。

    低频分量捕获全局趋势（适合 Mamba 的 SSM 建模）
    高频分量捕获局部波动（适合 GPT Attention 建模）
    """

    def __init__(self, feat_dim: int, d_model: int, seq_len: int,
                 method: str = 'fft', low_freq_ratio: float = 0.25,
                 dropout: float = 0.1):
        """
        Args:
            feat_dim: 输入特征维度（变量数）
            d_model: 嵌入维度
            seq_len: 序列长度
            method: 分解方法 ('fft' 或 'wavelet')
            low_freq_ratio: 低频分量占比
            dropout: dropout 率
        """
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.seq_len = seq_len
        self.method = method
        self.low_freq_ratio = low_freq_ratio

        # 低频分量编码器 → 送给 Mamba 路径
        self.low_freq_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

        # 高频 token 数量
        self.num_high_freq_tokens = 2

        # 高频分量编码器 → 作为额外 Token
        self.high_freq_token_proj = nn.Sequential(
            nn.Linear(feat_dim * seq_len, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * self.num_high_freq_tokens),
        )

        self.dropout = nn.Dropout(dropout)

        # 频域特征存储（用于可视化）
        self.last_freq_features = None

    def _fft_decompose(self, x: torch.Tensor) -> tuple:
        """
        FFT 分解：将时序分离为低频和高频分量。

        Args:
            x: [B, L, M] 输入时序

        Returns:
            low_freq: [B, M] 低频能量特征（每个变量的平均低频幅度）
            high_freq: [B, M, L] 高频分量重建的时域信号
        """
        B, L, M = x.shape

        # 对每个变量做 FFT
        xf = torch.fft.rfft(x, dim=1)  # [B, L//2+1, M]
        xf_mag = torch.abs(xf)

        # 低频分量：前 low_freq_ratio 的频率成分
        n_low = max(1, int(xf.shape[1] * self.low_freq_ratio))

        # 低频能量特征（每个变量的平均低频幅度）
        low_mag = xf_mag[:, :n_low, :].mean(dim=1)  # [B, M]

        # 高频分量：零化低频，逆变换得到高频时域信号
        xf_high = xf.clone()
        xf_high[:, :n_low, :] = 0
        x_high = torch.fft.irfft(xf_high, n=L, dim=1)  # [B, L, M]

        return low_mag, x_high

    def _wavelet_decompose(self, x: torch.Tensor) -> tuple:
        """
        简化的类小波分解（使用学习卷积实现）。

        通过不同尺度的卷积核模拟小波变换的多分辨率分解。

        Args:
            x: [B, L, M]

        Returns:
            low_freq: [B, M] 大尺度平滑特征
            high_freq: [B, M, L] 细节信号
        """
        B, L, M = x.shape

        # 大尺度平滑（模拟低频小波系数）
        kernel_size = max(3, L // 4)
        if kernel_size % 2 == 0:
            kernel_size += 1

        x_t = x.transpose(1, 2)  # [B, M, L]

        # 均值池化模拟低频近似
        low_freq = F.avg_pool1d(
            F.pad(x_t, (kernel_size // 2, kernel_size // 2), mode='replicate'),
            kernel_size=kernel_size, stride=1
        )[:, :, :L].mean(dim=-1)  # [B, M]

        # 细节信号 = 原始 - 低频近似
        low_freq_expanded = F.avg_pool1d(
            F.pad(x_t, (kernel_size // 2, kernel_size // 2), mode='replicate'),
            kernel_size=kernel_size, stride=1
        )[:, :, :L]  # [B, M, L]

        high_freq = (x_t - low_freq_expanded).transpose(1, 2)  # [B, L, M]

        return low_freq, high_freq

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, L, M] 原始时序输入

        Returns:
            low_freq_embed: [B, 1, d_model] 低频嵌入（用作 Mamba 的 context token）
            high_freq_tokens: [B, num_tokens, d_model] 高频 token（拼接到 GPT 输入）
        """
        B, L, M = x.shape

        # 频域分解
        if self.method == 'fft':
            low_freq, high_freq = self._fft_decompose(x)
        else:
            low_freq, high_freq = self._wavelet_decompose(x)

        # 保存用于可视化
        self.last_freq_features = {
            'low_freq': low_freq.detach(),
            'high_freq_energy': high_freq.abs().mean(dim=1).detach() if high_freq is not None else None,
        }

        # 低频编码 → [B, 1, d_model]
        low_freq_embed = self.low_freq_proj(low_freq).unsqueeze(1)  # [B, 1, d_model]
        low_freq_embed = self.dropout(low_freq_embed)

        # 高频编码 → [B, num_tokens, d_model]
        if high_freq is not None:
            high_freq_flat = high_freq.reshape(B, -1)  # [B, M*L]
            high_freq_embed = self.high_freq_token_proj(high_freq_flat)
            high_freq_embed = high_freq_embed.reshape(B, self.num_high_freq_tokens, self.d_model)
            high_freq_embed = self.dropout(high_freq_embed)
        else:
            high_freq_embed = torch.zeros(B, self.num_high_freq_tokens, self.d_model,
                                          device=x.device)

        return low_freq_embed, high_freq_embed

    def get_freq_features(self):
        """获取频域特征（用于可视化分析）"""
        return self.last_freq_features
