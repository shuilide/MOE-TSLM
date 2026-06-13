"""
Text-Temporal Alignment: Rich Natural Language Prompt for Time Series
======================================================================
方向四（增强版）：用自然语言 Prompt 激活 LLM。

改进点：
1. 丰富特征提取：偏度、峰度、过零率、熵、突变点检测
2. 多粒度描述：全局趋势 + 局部片段 + 统计数值（3 句话）
3. 学习型软 Prompt：与文本 Prompt 并行的可学习 embedding
4. 跨模态对比对齐：拉近文本与时序特征空间的距离
5. 领域感知前缀：根据数据集类型自动添加领域上下文
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple


class TimeSeriesDescriptor(nn.Module):
    """
    增强版时序描述器：多维度特征分析 + 多粒度文本生成。

    检测特征：
    - 趋势（方向 + 强度）
    - 周期性（自相关 + 可学习）
    - 方差水平
    - 偏度 (skewness)：分布不对称性
    - 峰度 (kurtosis)：尖峰 vs 平坦
    - 过零率：信号穿越均值频率
    - 香农熵：信号信息量
    - 突变点数量：局部跳变检测
    """

    def __init__(self, feat_dim: int, seq_len: int, hidden_dim: int = 128):
        super().__init__()
        self.feat_dim = feat_dim
        self.seq_len = seq_len

        # 统计特征维度：mean, std, max, min, skewness, kurtosis, zcr, entropy, peak_count = 9
        n_stats = 9

        self.feature_extractor = nn.Sequential(
            nn.Linear(feat_dim * n_stats, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        # 趋势分类器（5类：强上升/弱上升/平稳/弱下降/强下降）
        self.trend_classifier = nn.Linear(hidden_dim, 5)

        # 周期性回归
        self.periodicity_scorer = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())

        # 方差水平
        self.variance_scorer = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())

        # 噪声/复杂性评分
        self.complexity_scorer = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())

        # 局部突变编码器（用轻量 1D conv 检测片段级别的模式）
        self.local_pattern_encoder = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=7, padding=3, stride=2),
            nn.GELU(),
            nn.Conv1d(8, 16, kernel_size=5, padding=2, stride=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),  # 压缩为 4 个局部特征向量
        )

        # 局部描述投影
        self.local_desc_proj = nn.Linear(16, hidden_dim)

    def _compute_statistics(self, x: torch.Tensor):
        """
        扩展版统计特征提取。

        Args:
            x: [B, L, M]

        Returns:
            stats: [B, M*9]  每个变量的 9 个统计量
        """
        B = x.shape[0]
        eps = 1e-6

        x_mean = x.mean(dim=1)         # [B, M]
        x_std = x.std(dim=1) + eps      # [B, M]
        x_max = x.max(dim=1)[0]         # [B, M]
        x_min = x.min(dim=1)[0]         # [B, M]

        # 偏度 (skewness)
        x_diff = x - x_mean.unsqueeze(1)
        x_skew = (x_diff ** 3).mean(dim=1) / (x_std ** 3 + eps)

        # 峰度 (kurtosis)
        x_kurt = (x_diff ** 4).mean(dim=1) / (x_std ** 4 + eps) - 3

        # 过零率 (zero-crossing rate)
        x_centered = x_diff[:, :-1, :] * x_diff[:, 1:, :]
        x_zcr = (x_centered < 0).float().mean(dim=1)  # [B, M]

        # 香农熵 (entropy approximation) - 向量化，显存友好
        x_normalized = (x - x.min(dim=1, keepdim=True)[0]) / (
            x.max(dim=1, keepdim=True)[0] - x.min(dim=1, keepdim=True)[0] + eps
        )
        n_bins = 20
        x_binned = (x_normalized * (n_bins - 1)).long().clamp(0, n_bins - 1)  # [B, L, M]
        # scatter 直方图: 每个变量独立处理（显存 O(B * M * n_bins)，可控）
        entropy_list = []
        for m in range(x.shape[-1]):
            counts = torch.zeros(B, n_bins, device=x.device)
            idx_m = x_binned[:, :, m].unsqueeze(-1)  # [B, L, 1]
            ones = torch.ones_like(idx_m, dtype=torch.float32)
            counts.scatter_add_(1, idx_m[:, :, 0], ones.squeeze(-1))
            probs = counts / (x.shape[1] + eps)
            ent = -(probs * torch.log(probs + eps)).sum(dim=-1) / math.log(n_bins)  # [B]
            entropy_list.append(ent.unsqueeze(-1))
        x_entropy = torch.cat(entropy_list, dim=1)  # [B, M]

        # 突变点数量 (peak count): 用差分绝对值超过 2*std 的位置计数
        x_diff_abs = torch.abs(x[:, 1:, :] - x[:, :-1, :])  # [B, L-1, M]
        threshold = 2.0 * x_std.unsqueeze(1)  # [B, 1, M]
        x_peak = (x_diff_abs > threshold).float().mean(dim=1)  # [B, M]

        stats = torch.cat([
            x_mean, x_std, x_max, x_min,
            x_skew, x_kurt, x_zcr, x_entropy, x_peak
        ], dim=-1)  # [B, M*9]

        # 裁剪异常值
        stats = torch.clamp(stats, -10, 10)

        return stats

    def _estimate_periodicity(self, x: torch.Tensor):
        """自相关周期性估计（保留原有实现）"""
        B, L, M = x.shape
        if L < 4:
            return torch.zeros(B, device=x.device)

        x_centered = x - x.mean(dim=1, keepdim=True)
        acf_scores = []
        max_lag = min(L // 2, 20)
        for lag in range(2, max(max_lag, 3)):
            corr = (x_centered[:, lag:] * x_centered[:, :-lag]).mean(dim=(1, 2))
            acf_scores.append(corr)
        if acf_scores:
            acf = torch.stack(acf_scores, dim=0).abs().max(dim=0)[0]
        else:
            acf = torch.zeros(B, device=x.device)
        return acf.clamp(0, 1)

    def _analyze_local_segments(self, x: torch.Tensor):
        """
        分析序列的局部片段模式。

        Args:
            x: [B, L, M]

        Returns:
            local_feat: [B, 16, 4] — 4 个局部片段的 16 维特征
        """
        B, L, M = x.shape
        # 取第一个变量（或平均）做局部分析
        x_mono = x[:, :, 0:1] if M > 1 else x  # [B, L, 1]
        x_mono = x_mono.transpose(1, 2)  # [B, 1, L]

        local_feat = self.local_pattern_encoder(x_mono)  # [B, 16, 4]
        return local_feat

    def _generate_local_descriptions(self, local_feat: torch.Tensor):
        """
        根据局部片段特征生成文字描述。

        Args:
            local_feat: [B, 16, 4]

        Returns:
            local_descs: List[str]
        """
        B = local_feat.shape[0]
        projected = self.local_desc_proj(local_feat.transpose(1, 2))  # [B, 4, hidden]

        # 计算每个片段的能量和变化
        energy = projected.norm(dim=-1)  # [B, 4]
        variation = (projected[:, 1:, :] - projected[:, :-1, :]).norm(dim=-1)  # [B, 3]

        descs = []
        for b in range(B):
            # 查找最大能量和最大变化的位置
            max_en_idx = energy[b].argmax().item()
            max_var_idx = variation[b].argmax().item() if variation.shape[1] > 0 else 0

            seg_names = ["first", "second", "third", "fourth"]
            quarters = ["early", "early-middle", "middle-late", "late"]
            max_en_seg = seg_names[min(max_en_idx, 3)]
            max_var_seg = quarters[min(max_var_idx, 2)]

            desc = (f"In the {max_en_seg} quarter, energy peaks; "
                    f"the {max_var_seg} region shows the most abrupt changes.")
            descs.append(desc)

        return descs

    def _generate_global_description(self, trend_label: int, periodicity: float,
                                      variance: float, complexity: float,
                                      skewness: torch.Tensor, zero_cross: torch.Tensor):
        """生成全局趋势描述（增强版，多维度组合）。"""
        # 趋势描述（5 档）
        trend_map = {
            0: "strongly upward", 1: "slightly upward", 2: "stable",
            3: "slightly downward", 4: "strongly downward"
        }
        trend_text = trend_map[trend_label]

        # 周期性
        if periodicity > 0.7:
            per_text = "highly periodic"
        elif periodicity > 0.4:
            per_text = "moderately periodic"
        else:
            per_text = "non-periodic"

        # 方差
        if variance > 0.7:
            var_text = "highly volatile"
        elif variance > 0.4:
            var_text = "moderately variable"
        else:
            var_text = "smooth and stable"

        # 复杂度
        if complexity > 0.7:
            comp_text = "complex and noisy"
        elif complexity > 0.4:
            comp_text = "moderately complex"
        else:
            comp_text = "simple and predictable"

        # 偏度
        skew_val = skewness.abs().mean().item()
        if abs(skewness.mean().item()) > 0.5:
            skew_dir = "right" if skewness.mean().item() > 0 else "left"
            skew_text = f"positively skewed" if skew_dir == "right" else f"negatively skewed"
        else:
            skew_text = "symmetrically distributed"

        desc = (f"The signal exhibits a {trend_text} trend, "
                f"is {per_text} and {var_text}, "
                f"appearing {comp_text} and {skew_text}.")

        return desc

    def _generate_numerical_description(self, x: torch.Tensor):
        """生成数值统计描述（精确值）。"""
        B = x.shape[0]
        descs = []
        for b in range(B):
            x_b = x[b]  # [L, M]
            mean_val = x_b.mean().item()
            std_val = x_b.std().item()
            max_val = x_b.max().item()
            min_val = x_b.min().item()
            desc = (f"Stats: mean={mean_val:.2f}, std={std_val:.2f}, "
                    f"max={max_val:.2f}, min={min_val:.2f}.")
            descs.append(desc)
        return descs

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, L, M]

        Returns:
            descriptions: List[str]  每个样本 3 句话
            feature_dict: dict
        """
        B = x.shape[0]

        # 扩展统计特征
        stats = self._compute_statistics(x)  # [B, M*9]
        features = self.feature_extractor(stats)  # [B, hidden]

        # 趋势
        trend_logits = self.trend_classifier(features)  # [B, 5]
        trend_labels = torch.argmax(trend_logits, dim=-1)  # [B]

        # 周期性
        periodicity = self.periodicity_scorer(features).squeeze(-1)
        acf_periodicity = self._estimate_periodicity(x)
        periodicity = 0.7 * periodicity + 0.3 * acf_periodicity

        # 方差
        variance = self.variance_scorer(features).squeeze(-1)

        # 复杂度
        complexity = self.complexity_scorer(features).squeeze(-1)

        # 偏度（直接计算，不用学习）
        x_mean = x.mean(dim=1)
        x_std = x.std(dim=1) + 1e-6
        skewness = ((x - x_mean.unsqueeze(1)) ** 3).mean(dim=1) / (x_std ** 3 + 1e-6)

        # 过零率: 相邻点符号变化 = 穿越均值
        x_centered = x - x_mean.unsqueeze(1)  # [B, L, M]
        x_diff_sign = x_centered[:, :-1, :] * x_centered[:, 1:, :]  # [B, L-1, M]
        zero_cross = (x_diff_sign < 0).float().mean(dim=1)  # [B, M]

        # 局部片段
        local_feat = self._analyze_local_segments(x)
        local_descs = self._generate_local_descriptions(local_feat)

        # 生成三类描述
        multi_descriptions = []
        for b in range(B):
            global_desc = self._generate_global_description(
                trend_labels[b].item(), periodicity[b].item(),
                variance[b].item(), complexity[b].item(),
                skewness[b], zero_cross[b]
            )
            local_desc = local_descs[b]
            numeric_desc = self._generate_numerical_description(x[b:b + 1])[0]

            # 合并为多句文本
            combined = f"{global_desc} {local_desc} {numeric_desc}"
            multi_descriptions.append(combined)

        return multi_descriptions, {
            'trend_labels': trend_labels,
            'periodicity': periodicity,
            'variance': variance,
            'complexity': complexity,
            'skewness': skewness,
            'features': features,
            'local_feat': local_feat,
        }


class SoftPromptEmbedding(nn.Module):
    """
    可学习软 Prompt：与文本 Prompt 并行的可优化 Embedding。

    初始化：从时序特征提取器的输出做线性投影得到初始 embedding，
    训练过程中端到端优化，弥补纯文本 Prompt 的语义 gap。
    """

    def __init__(self, num_tokens: int = 4, d_model: int = 768,
                 hidden_dim: int = 128):
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model

        # 软 Prompt embedding（直接可学习）
        self.soft_prompts = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)

        # 从时序特征生成初始化（用于首次赋值）
        self.feature_to_prompt = nn.Sequential(
            nn.Linear(hidden_dim, d_model * num_tokens // 2),
            nn.GELU(),
            nn.Linear(d_model * num_tokens // 2, d_model * num_tokens),
        )

        # 深度 Prompt 投影（逐层变换增强表达能力）
        self.prompt_transform = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        self._initialized = False

    def initialize_from_features(self, features: torch.Tensor):
        """
        用全局时序特征初始化软 Prompt（仅在首次前向调用时）。

        Args:
            features: [B, hidden_dim]
        """
        if self._initialized:
            return

        with torch.no_grad():
            B = features.shape[0]
            projected = self.feature_to_prompt(features.mean(dim=0, keepdim=True))
            projected = projected.reshape(self.num_tokens, self.d_model)
            self.soft_prompts.data = projected * 0.1 + self.soft_prompts.data * 0.9

        self._initialized = True

    def forward(self, batch_size: int, features: Optional[torch.Tensor] = None):
        """
        Args:
            batch_size: 批次大小
            features: [B, hidden_dim] 可选，用于初始化

        Returns:
            soft_emb: [B, num_tokens, d_model]
        """
        if features is not None and not self._initialized:
            self.initialize_from_features(features)

        # 扩展 batch 维度 + 深度变换
        soft_emb = self.soft_prompts.unsqueeze(0).expand(batch_size, -1, -1)  # [B, N, D]
        soft_emb = self.prompt_transform(soft_emb)

        return soft_emb


class CrossModalAligner(nn.Module):
    """
    跨模态对比对齐模块：拉近文本 Embedding 与时序 Pooled Feature 的距离。

    通过计算 cosine similarity loss 作为正则化项，
    帮助文本 Prompt 的语义空间与时序特征空间对齐。
    """

    def __init__(self, d_model: int = 768, temperature: float = 0.07):
        super().__init__()
        self.d_model = d_model
        self.temperature = temperature

        # 文本侧投影
        self.text_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # 时序侧投影
        self.ts_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, text_emb: torch.Tensor, ts_feat: torch.Tensor):
        """
        Args:
            text_emb: [B, T, d_model] 文本 Embedding（含 soft prompt 拼接）
            ts_feat:  [B, d_model] 时序池化特征

        Returns:
            align_loss: scalar 对比对齐损失
            cosine_sim: [B] 各样本的余弦相似度（用于监控）
        """
        # 文本侧：取 mean pooling
        text_pooled = text_emb.mean(dim=1)  # [B, D]
        text_pooled = self.text_proj(text_pooled)

        # 时序侧
        ts_pooled = self.ts_proj(ts_feat)  # [B, D]

        # 归一化
        text_norm = F.normalize(text_pooled, dim=-1)
        ts_norm = F.normalize(ts_pooled, dim=-1)

        # 余弦相似度
        cosine_sim = (text_norm * ts_norm).sum(dim=-1)  # [B]

        # 对齐损失：希望 similarity → 1
        align_loss = (1.0 - cosine_sim).mean()

        return align_loss, cosine_sim.detach()


class TextPromptEncoder(nn.Module):
    """
    文本 Prompt 编码器：将自然语言描述编码为 GPT2 Embedding。
    使用 GPT2 Tokenizer + wte 获取 embedding。
    """

    def __init__(self, gpt2_model, d_model: int, max_text_len: int = 20):
        super().__init__()
        self.gpt2_model = gpt2_model
        self.d_model = d_model
        self.max_text_len = max_text_len

        from transformers import GPT2Tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def encode_text(self, text_list: list):
        tokens = self.tokenizer(
            text_list,
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            max_length=self.max_text_len,
        )
        input_ids = tokens['input_ids'].to(self.gpt2_model.device)
        attention_mask = tokens['attention_mask'].to(self.gpt2_model.device)

        with torch.no_grad():
            text_embeddings = self.gpt2_model.wte(input_ids)

        return text_embeddings, attention_mask


class DomainPrefixManager:
    """
    领域感知前缀管理器：根据数据类名自动添加领域上下文前缀。

    不同领域的 Prompt 前缀可以激活 GPT2 不同的先验知识。
    """

    DOMAIN_MAP = {
        # 运动类
        'cricket': "In sports motion analysis, ",
        'natops': "In aviation motion tracking, ",
        'basicmotions': "In human motion capture, ",
        'handmovementdirection': "In gesture recognition, ",
        'handwriting': "In handwriting analysis, ",
        'fingermovements': "In fine motor tracking, ",
        'racketsports': "In racket sport analysis, ",
        'standwalkjump': "In activity recognition, ",
        'uwavegesturelibrary': "In gesture classification, ",
        'charactertrajectories': "In trajectory analysis, ",
        'eigenworms': "In nematode motion analysis, ",
        # 医疗/生理类
        'heartbeat': "In cardiac monitoring, ",
        'epilepsy': "In EEG seizure detection, ",
        'selfregulationscp1': "In brain-computer interface, ",
        'selfregulationscp2': "In neurofeedback analysis, ",
        'motorimagery': "In motor imagery BCI, ",
        'atrial fibrillation': "In arrhythmia detection, ",
        # 语音类
        'articularywordrecognition': "In speech articulation, ",
        'spokenarabicdigits': "In spoken digit recognition, ",
        'japanesevowels': "In vowel phonation analysis, ",
        'phonemespectra': "In phoneme classification, ",
        # 视觉/传感器类
        'facedetection': "In facial expression recognition, ",
        'cricket': "In sports motion analysis, ",
        'duckduckgeese': "In audio event detection, ",
        'ering': "In finger gesture recognition, ",
        'insectwingbeat': "In insect flight analysis, ",
        'libras': "In sign language recognition, ",
        'lsst': "In astronomical time series, ",
        'pems-sf': "In traffic flow analysis, ",
        'ethanolconcentration': "In chemical sensing, ",
        'pendigits': "In digit trajectory recognition, ",
    }

    @classmethod
    def get_prefix(cls, data_class_name: str) -> str:
        """根据数据类名获取领域前缀。"""
        key = data_class_name.lower().replace('_', '').replace('-', '')
        return cls.DOMAIN_MAP.get(key, "In time series analysis, ")


class TextPromptManager(nn.Module):
    """
    文本 Prompt 增强管理器（v2 升级版）。

    流程：
    1. TimeSeriesDescriptor 分析序列 → 多粒度文本描述
    2. DomainPrefixManager 添加领域前缀
    3. TextPromptEncoder 编码文本 → Text Embedding
    4. SoftPromptEmbedding 生成可学习软 Prompt
    5. 拼接 [SoftPrompt, TextPrompt] → 最终 Prompt Embedding
    6. CrossModalAligner 计算对齐损失（存储到 self.last_align_loss）
    """

    def __init__(self, gpt2_model, feat_dim: int, seq_len: int,
                 d_model: int, max_text_len: int = 30,
                 data_class_name: str = ''):
        super().__init__()
        self.descriptor = TimeSeriesDescriptor(feat_dim, seq_len, hidden_dim=128)
        self.encoder = TextPromptEncoder(gpt2_model, d_model, max_text_len)
        self.d_model = d_model
        self.max_text_len = max_text_len

        # 软 Prompt（4 个可学习 token）
        self.soft_prompt_len = 4
        self.soft_prompt = SoftPromptEmbedding(
            num_tokens=self.soft_prompt_len, d_model=d_model, hidden_dim=128
        )

        # 跨模态对齐器
        self.aligner = CrossModalAligner(d_model=d_model, temperature=0.07)
        self.align_weight = 0.1  # hardcode 对齐损失权重

        # 领域前缀
        self.domain_prefix = DomainPrefixManager.get_prefix(data_class_name)

        # 可学习的文本 Prompt 投影
        self.text_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # 时序特征到 d_model 维度的投影（用于对齐器）
        self.ts_feat_proj = nn.Linear(128, d_model)

        # 存储对齐损失
        self.last_align_loss = torch.tensor(0.0)
        self.last_cosine_sim = torch.tensor(0.0)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, L, M] 原始时序输入

        Returns:
            total_embed: [B, soft_prompt_len + max_text_len, d_model]
            descriptions: List[str] 生成的多粒度文本描述
        """
        B = x.shape[0]

        # Step 1: 多粒度文本描述
        raw_descriptions, features_dict = self.descriptor(x)

        # Step 2: 添加领域前缀
        descriptions = [f"{self.domain_prefix}{d}" for d in raw_descriptions]

        # Step 3: 编码文本为 Embedding
        text_emb, _ = self.encoder.encode_text(descriptions)  # [B, T_text, D]
        text_emb = self.text_proj(text_emb)  # 可学习投影

        # Step 4: 生成软 Prompt
        soft_emb = self.soft_prompt(B, features_dict['features'])  # [B, N_soft, D]

        # Step 5: 拼接 [SoftPrompt, TextPrompt]
        total_embed = torch.cat([soft_emb, text_emb], dim=1)  # [B, N_soft + T_text, D]

        # Step 6: 计算对齐损失
        ts_feat = features_dict['features']  # [B, hidden_dim=128]
        ts_pooled = self.ts_feat_proj(ts_feat)  # [B, d_model] 学习投影

        self.last_align_loss, self.last_cosine_sim = self.aligner(total_embed, ts_pooled)

        return total_embed, descriptions

    def get_align_loss(self):
        """返回对齐损失（用于训练时累加到总损失）。"""
        return self.last_align_loss * self.align_weight

    def get_cosine_sim(self):
        """返回平均余弦相似度（用于监控）。"""
        return self.last_cosine_sim.mean()
