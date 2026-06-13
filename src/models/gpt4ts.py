"""
GPT4TS-Mamba2 with Five Innovations
====================================
基于 GPT4TS-Mamba2 扩展，集成五大创新方向：

方向一：TimeMoE - 动态路由 Mixture-of-Experts
方向二：Freq-FPT - 频域-时域双模态对齐
方向三：SS-LoRA - State-Space Low-Rank Adaptation
方向四：Text-Temporal - 文本-时序跨模态对齐
方向五：Task Extension - 生成与可解释异常检测

所有新功能通过配置参数控制，默认关闭，保持向后兼容。
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import types

from transformers import GPT2ForSequenceClassification
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers.models.gpt2.configuration_gpt2 import GPT2Config
from transformers import BertTokenizer, BertModel
from einops import rearrange
from models.embed import DataEmbedding, DataEmbedding_wo_time

try:
    from mamba_ssm import Mamba2

    MAMBA2_AVAILABLE = True
    print("✓ Using official mamba-ssm (CUDA accelerated)")
except ImportError:
    MAMBA2_AVAILABLE = False
    from models.mamba_simple import Mamba2Block

    print("✓ Using pure PyTorch Mamba-2 (no installation needed)")


def _create_mamba_block(d_model: int, use_official: bool):
    """工厂函数：创建 Mamba2 或 Mamba2Block 实例。"""
    if use_official:
        return Mamba2(
            d_model=d_model, d_state=16, d_conv=4, expand=2, headdim=128
        )
    else:
        return Mamba2Block(
            d_model=d_model, d_state=16, d_conv=4, expand=2, headdim=128
        )


# ==========================================
# 原有：平行 Mamba-Attention 适配器模块（静态门控版本，向后兼容）
# ==========================================
class ParallelMambaAdapter(nn.Module):
    def __init__(self, gpt_layer, d_model, use_official_mamba: bool):
        super().__init__()
        self.gpt_layer = gpt_layer
        self.use_official_mamba = use_official_mamba

        self.mamba = _create_mamba_block(d_model, use_official_mamba)
        self.gate = nn.Parameter(torch.ones(1) * 0.1)
        self.mamba_ln = nn.LayerNorm(d_model)

    def forward(self, hidden_states, *args, **kwargs):
        with torch.no_grad():
            gpt_out = self.gpt_layer(hidden_states, *args, **kwargs)[0]

        mamba_out = self.mamba(self.mamba_ln(hidden_states))
        if isinstance(mamba_out, tuple):
            mamba_out = mamba_out[0]

        output = gpt_out + self.gate * mamba_out
        return (output, None)

    def get_gate_value(self):
        return self.gate.item()

    def set_gate_initial(self, initial_value=0.1):
        with torch.no_grad():
            self.gate.fill_(initial_value)


# ==========================================
# SS-LoRA 注入：Hook 方式注入 SSM 到 GPT Attention 的 QKV 投影
# ==========================================
def _inject_ss_lora_hook(attn_module, ss_lora_instance):
    """
    为 GPT2Attention 的 c_attn 注册 forward hook，
    在 QKV 投影输出后叠加 SS-LoRA 修正项。
    """
    original_forward = attn_module.c_attn.forward
    lora = ss_lora_instance
    d_model = attn_module.embed_dim  # GPT2 的 head_dim * num_heads

    def hooked_c_attn_forward(self, x):
        out = original_forward(x)
        # out: [B, L, 3*d_model] — fused QKV
        q_delta, k_delta, v_delta = lora(x)  # 各 [B, L, d_model]
        q, k, v = out.split(d_model, dim=-1)
        q = q + q_delta
        k = k + k_delta
        v = v + v_delta
        return torch.cat([q, k, v], dim=-1)

    attn_module.c_attn.forward = types.MethodType(hooked_c_attn_forward, attn_module.c_attn)


def _apply_ss_lora_to_gpt2(gpt2_model, rank: int = 4):
    """将 SS-LoRA 注入 GPT2 每一层的 Attention QKV 投影。
    对于 ParallelMambaAdapter / TimeMoELayer 包裹的层，穿透到内部 GPT 层的 attn。"""
    from models.ss_lora import SSLoRAModule

    ss_lora_list = nn.ModuleList()
    for layer in gpt2_model.h:
        # 穿透 wrapper 获取底层 GPT2Block 的 attn
        if hasattr(layer, 'gpt_layer'):
            attn = layer.gpt_layer.attn
        else:
            attn = layer.attn

        ss_lora = SSLoRAModule(
            d_model=gpt2_model.config.n_embd,
            n_head=gpt2_model.config.n_head,
            rank=rank,
        )
        _inject_ss_lora_hook(attn, ss_lora)
        ss_lora_list.append(ss_lora)

    return ss_lora_list


# ==========================================
# 主模型：gpt4ts（扩展版）
# ==========================================
class gpt4ts(nn.Module):
    def __init__(self, config, data):
        super(gpt4ts, self).__init__()

        # ---- 基础参数 ----
        self.pred_len = 0
        self.seq_len = data.max_seq_len
        self.max_len = data.max_seq_len
        self.patch_size = config['patch_size']
        self.stride = config['stride']
        self.gpt_layers = config.get('gpt_layers', 6)
        self.feat_dim = data.feature_df.shape[1]
        self.num_classes = len(data.class_names)
        self.d_model = config['d_model']
        self.task = config.get('task', 'classification')

        assert self.d_model == 768, "GPT2-small requires d_model=768"

        # ---- 配置读取：五大创新方向 ----
        self.use_moe = config.get('use_moe', False)
        self.moe_top_k = config.get('moe_top_k', 1)
        self.use_freq_embedding = config.get('use_freq_embedding', False)
        self.freq_method = config.get('freq_method', 'fft')
        self.use_ss_lora = config.get('use_ss_lora', False)
        self.ss_lora_rank = config.get('ss_lora_rank', 4)
        self.use_text_prompt = config.get('use_text_prompt', False)

        # ---- Patch 计算 ----
        self.patch_num = (self.seq_len - self.patch_size) // self.stride + 1
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
        self.patch_num += 1  # padding 产生 +1

        self.enc_embedding = DataEmbedding(
            self.feat_dim * self.patch_size, config['d_model'], config['dropout']
        )

        # ---- GPT2 骨干网络 ----
        use_pretrained = not config.get('no_pretrained', False)
        if use_pretrained:
            self.gpt2 = GPT2Model.from_pretrained(
                'gpt2', output_hidden_states=False, output_attentions=False
            )
            print("✓ Loading pre-trained GPT-2 weights (Frozen)")
        else:
            gpt2_config = GPT2Config(
                n_positions=1024, n_embd=768, n_layer=12, n_head=12, n_inner=3072
            )
            self.gpt2 = GPT2Model(gpt2_config)
            print("✓ Using randomly initialized GPT-2 (From Scratch, Frozen)")

        # ---- 扩展位置编码 ----
        extra_tokens_capacity = 0
        if not config.get('no_stat_prompt', False):
            extra_tokens_capacity += 1
        if self.use_freq_embedding:
            extra_tokens_capacity += 2  # high_freq tokens
        if self.use_text_prompt:
            extra_tokens_capacity += 34  # 4 soft + 30 text tokens

        max_patch_num = (
            (self.max_len - self.patch_size) // self.stride + 2 + extra_tokens_capacity
        )

        if max_patch_num > self.gpt2.config.n_positions:
            old_n_positions = self.gpt2.config.n_positions
            old_wpe = self.gpt2.wpe.weight.data.clone()
            new_wpe = torch.zeros(max_patch_num, self.d_model)
            with torch.no_grad():
                for i in range(max_patch_num):
                    frac = i * (old_n_positions - 1) / max(max_patch_num - 1, 1)
                    lo = int(frac)
                    hi = min(lo + 1, old_n_positions - 1)
                    w = frac - lo
                    new_wpe[i] = (1 - w) * old_wpe[lo] + w * old_wpe[hi]
            new_wpe_emb = nn.Embedding(max_patch_num, self.d_model)
            new_wpe_emb.weight.data = new_wpe
            self.gpt2.wpe = new_wpe_emb
            self.gpt2.config.n_positions = max_patch_num
            self.gpt2.config.max_position_embeddings = max_patch_num
            print(f"✓ Extended GPT2 position encoding: {old_n_positions} -> {max_patch_num}")

        # ==========================================
        # 方向一：统计特征 Prompt（原始创新，保留）
        # ==========================================
        self.use_stat_prompt = not config.get('no_stat_prompt', False)
        if self.use_stat_prompt:
            self.prompt_generator = nn.Sequential(
                nn.Linear(self.feat_dim * 4, self.d_model // 2),
                nn.GELU(),
                nn.Linear(self.d_model // 2, self.d_model),
            )
            self.patch_num += 1
            print("✓ Stat Prompt enabled")
        else:
            print("✓ Stat Prompt disabled")

        # ==========================================
        # 方向二：频域嵌入（Freq-FPT）
        # ==========================================
        if self.use_freq_embedding:
            from models.freq_embedding import FrequencyEmbedding

            self.freq_embedding = FrequencyEmbedding(
                feat_dim=self.feat_dim, d_model=self.d_model,
                seq_len=self.seq_len, method=self.freq_method,
            )
            self.patch_num += self.freq_embedding.num_high_freq_tokens
            print(f"✓ Freq-FPT enabled (method={self.freq_method}, +{self.freq_embedding.num_high_freq_tokens} tokens)")
        else:
            self.freq_embedding = None

        # ==========================================
        # 方向四：文本 Prompt（Text-Temporal Alignment）
        # ==========================================
        if self.use_text_prompt:
            from models.text_prompt import TextPromptManager

            self.text_prompt = TextPromptManager(
                gpt2_model=self.gpt2,
                feat_dim=self.feat_dim,
                seq_len=self.seq_len,
                d_model=self.d_model,
                max_text_len=30,
                data_class_name=config.get('data_class', ''),
            )
            self.patch_num += 34  # 4 soft + 30 text tokens
            print("✓ Text Prompt enabled (+34 tokens: 4 soft + 30 text)")
        else:
            self.text_prompt = None

        # ==========================================
        # 方向一 + 原始：Mamba 适配器层替换
        # ==========================================
        replace_last_n_layers = config.get('num_mamba_layers', 2)

        if replace_last_n_layers > 0:
            for i in range(replace_last_n_layers):
                layer_idx = self.gpt_layers - 1 - i
                original_gpt_layer = self.gpt2.h[layer_idx]

                if self.use_moe:
                    # MoE 动态路由版本
                    from models.moe import TimeMoELayer

                    mamba_block = _create_mamba_block(self.d_model, MAMBA2_AVAILABLE)
                    self.gpt2.h[layer_idx] = TimeMoELayer(
                        gpt_layer=original_gpt_layer,
                        d_model=self.d_model,
                        mamba_block=mamba_block,
                        top_k=self.moe_top_k,
                    )
                else:
                    # 静态门控版本（原始行为）
                    self.gpt2.h[layer_idx] = ParallelMambaAdapter(
                        gpt_layer=original_gpt_layer,
                        d_model=config['d_model'],
                        use_official_mamba=MAMBA2_AVAILABLE,
                    )

            adapter_type = "TimeMoE (dynamic routing)" if self.use_moe else "Parallel Mamba-Attention Adapters"
            print(f"✓ Replaced last {replace_last_n_layers} layers with {adapter_type}")
        else:
            print("✓ Using pure GPT2 without Mamba adapters (baseline)")

        self.gpt2.h = self.gpt2.h[:self.gpt_layers]

        # ==========================================
        # 方向三：SS-LoRA（注入到 GPT Attention QKV）
        # ==========================================
        self.ss_lora_modules = None
        if self.use_ss_lora:
            self.ss_lora_modules = _apply_ss_lora_to_gpt2(
                self.gpt2, rank=self.ss_lora_rank
            )
            print(f"✓ SS-LoRA enabled (rank={self.ss_lora_rank})")

        # ---- 冻结/解冻逻辑 ----
        for name, param in self.gpt2.named_parameters():
            if 'ln' in name or 'wpe' in name or 'mamba' in name.lower() or 'gate' in name.lower():
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.act = F.gelu
        self.dropout = nn.Dropout(config['dropout'])

        # ==========================================
        # 方向五：任务相关头 + 原始分类头
        # ==========================================
        self.use_attn_pooling = not config.get('no_attn_pooling', False)

        if self.task == 'classification':
            self._build_classification_head()
        elif self.task == 'generation':
            self._build_generation_head()
        elif self.task == 'anomaly_detection':
            self._build_anomaly_head()
        else:
            # fallback: classification
            self._build_classification_head()

        # 中间结果存储
        self.last_attention_weights = None
        self.last_pooled_feature = None

    # ---------- Head Builders ----------

    def _build_classification_head(self):
        if self.use_attn_pooling:
            self.cls_query = nn.Parameter(torch.randn(1, 1, self.d_model))
            self.pool_attention = nn.MultiheadAttention(
                embed_dim=self.d_model, num_heads=8, batch_first=True
            )
            self.pool_ln = nn.LayerNorm(self.d_model)
            self.out_layer = nn.Linear(self.d_model, self.num_classes)
            print("✓ Classification head: Attention Pooling")
        else:
            self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
            self.ln_proj = nn.LayerNorm(self.d_model)
            self.out_layer = nn.Linear(self.d_model, self.num_classes)
            print("✓ Classification head: Adaptive Pooling")

    def _build_generation_head(self):
        """因果生成 Decoder：自回归预测未来时间步。"""
        self.gen_horizon = getattr(self, 'pred_len', 24) or 24  # 默认预测24步

        # 解码器：从 GPT 输出预测下一个时间步的值
        self.gen_decoder = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.feat_dim * 2),  # mean + log_var per feature
        )

        # 位置编码（用于生成时的因果位置）
        self.gen_pos_embed = nn.Embedding(self.gen_horizon, self.d_model)

        print(f"✓ Generation head: causal decoder, horizon={self.gen_horizon}")

    def _build_anomaly_head(self):
        """可解释异常检测头。"""
        # 异常得分（per time step）
        self.anomaly_scorer = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),  # 每个时间步的异常得分
            nn.Sigmoid(),
        )

        # 异常类型分类（Spike / Drift / LevelShift / Normal）
        self.anomaly_type_classifier = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 4),  # 4类：正常、尖峰、漂移、水平偏移
        )

        self.anomaly_type_names = ['Normal', 'Spike', 'Drift', 'LevelShift']

        if self.use_attn_pooling:
            self.cls_query = nn.Parameter(torch.randn(1, 1, self.d_model))
            self.pool_attention = nn.MultiheadAttention(
                embed_dim=self.d_model, num_heads=8, batch_first=True
            )
            self.pool_ln = nn.LayerNorm(self.d_model)
        else:
            self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
            self.ln_proj = nn.LayerNorm(self.d_model)

        print("✓ Anomaly Detection head: scorer + type classifier")

    # ---------- Forward ----------

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None, mask=None):
        B, L, M = x_enc.shape

        extra_tokens = []  # 额外前置 token 列表

        # ---- 统计特征 Prompt ----
        if self.use_stat_prompt:
            x_mean = x_enc.mean(dim=1)
            x_std = x_enc.std(dim=1)
            x_max = x_enc.max(dim=1)[0]
            x_min = x_enc.min(dim=1)[0]
            stats = torch.cat([x_mean, x_std, x_max, x_min], dim=-1)
            prompt_token = self.prompt_generator(stats).unsqueeze(1)  # [B, 1, D]
            extra_tokens.append(prompt_token)

        # ---- 频域嵌入 ----
        if self.use_freq_embedding:
            low_embed, high_tokens = self.freq_embedding(x_enc)
            # high_freq tokens 拼接到输入序列前
            extra_tokens.append(high_tokens)  # [B, num_tokens, D]
            # low_freq embed 可额外作为 Mamba 侧的条件输入（此处存储但不直接拼接）
            # MoE 路由器可参考低频信息（本版通过 Router 自动学习）

        # ---- 文本 Prompt ----
        if self.use_text_prompt:
            text_emb, descriptions = self.text_prompt(x_enc)
            extra_tokens.append(text_emb.to(x_enc.device))  # [B, T, D]

        # ---- Patch 处理 ----
        input_x = rearrange(x_enc, 'b l m -> b m l')
        input_x = self.padding_patch_layer(input_x)
        input_x = input_x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        input_x = rearrange(input_x, 'b m n p -> b n (p m)')

        outputs = self.enc_embedding(input_x, None)
        outputs = self.dropout(outputs)  # [B, N, D]

        # ---- 拼接所有额外 Token ----
        if extra_tokens:
            outputs = torch.cat(extra_tokens + [outputs], dim=1)

        # ---- GPT2 骨干 ----
        outputs = self.gpt2(inputs_embeds=outputs).last_hidden_state
        outputs = self.dropout(outputs)
        outputs = self.act(outputs).contiguous()  # [B, total_N, D]

        # ---- 任务分支 ----
        if self.task == 'classification':
            return self._forward_classification(outputs, B)
        elif self.task == 'generation':
            return self._forward_generation(outputs, B)
        elif self.task == 'anomaly_detection':
            return self._forward_anomaly(outputs, B, x_enc)
        else:
            return self._forward_classification(outputs, B)

    def _forward_classification(self, outputs, B):
        if self.use_attn_pooling:
            query = self.cls_query.expand(B, -1, -1)
            pooled_out, attn_weights = self.pool_attention(query, outputs, outputs)
            self.last_attention_weights = attn_weights
            pooled_out = pooled_out.squeeze(1)
            pooled_out = self.pool_ln(pooled_out)
            self.last_pooled_feature = pooled_out
            logits = self.out_layer(pooled_out)
        else:
            outputs_t = outputs.transpose(1, 2)
            pooled = self.adaptive_pool(outputs_t).squeeze(-1)
            pooled = self.ln_proj(pooled)
            self.last_pooled_feature = pooled
            logits = self.out_layer(pooled)

        return logits

    def _forward_generation(self, outputs, B):
        """
        因果生成前向传播。

        输入历史序列通过 GPT 编码后，使用因果 Decoder 自回归生成未来序列。

        Returns:
            pred_mean: [B, horizon, feat_dim] 预测均值
            pred_logvar: [B, horizon, feat_dim] 预测对数方差
        """
        # 取最后一个有效 token 作为解码起点
        context = outputs[:, -1, :]  # [B, D]

        pred_means = []
        pred_logvars = []

        for t in range(self.gen_horizon):
            # 注入位置信息
            pos_emb = self.gen_pos_embed(torch.tensor([t], device=outputs.device))
            pos_emb = pos_emb.unsqueeze(0).expand(B, -1)  # [B, D]

            context_with_pos = context + pos_emb

            # 解码
            gen_out = self.gen_decoder(context_with_pos)  # [B, feat_dim * 2]
            mean = gen_out[:, :self.feat_dim]             # [B, feat_dim]
            logvar = gen_out[:, self.feat_dim:]           # [B, feat_dim]

            pred_means.append(mean.unsqueeze(1))
            pred_logvars.append(logvar.unsqueeze(1))

            # 自回归：用预测值更新 context（简单线性投影）
            context_proj = nn.functional.linear(mean, torch.eye(self.feat_dim, self.d_model, device=outputs.device)) \
                if self.feat_dim == self.d_model else \
                nn.functional.linear(mean, torch.randn(self.feat_dim, self.d_model, device=outputs.device) * 0.02)
            context = context * 0.9 + context_proj * 0.1

        pred_mean = torch.cat(pred_means, dim=1)       # [B, horizon, feat_dim]
        pred_logvar = torch.cat(pred_logvars, dim=1)   # [B, horizon, feat_dim]

        return (pred_mean, pred_logvar)

    def _forward_anomaly(self, outputs, B, x_enc):
        """
        可解释异常检测前向传播。

        Returns:
            anomaly_scores: [B, L] 每个时间步的异常得分
            anomaly_types: [B, L] 异常类型索引 (0=Normal,1=Spike,2=Drift,3=LevelShift)
            anomaly_logits: [B, L, 4] 异常类型分类 logits
        """
        L = x_enc.shape[1]

        # 获取每个 patch 对应的输出
        # outputs 包含 extra tokens，需要裁剪
        patch_start = outputs.shape[1] - (self.patch_num - sum(
            [1 if self.use_stat_prompt else 0,
             2 if self.use_freq_embedding else 0,
             34 if self.use_text_prompt else 0]
        ))
        patch_outputs = outputs[:, patch_start:, :]  # [B, N_patches, D]

        # 上采样到原序列长度（简单插值）
        if patch_outputs.shape[1] != L:
            patch_outputs_t = patch_outputs.transpose(1, 2)  # [B, D, N]
            patch_outputs_t = F.interpolate(patch_outputs_t, size=L, mode='linear')
            patch_outputs = patch_outputs_t.transpose(1, 2)  # [B, L, D]
        else:
            patch_outputs = patch_outputs[:, :L, :]

        # 异常得分
        anomaly_scores = self.anomaly_scorer(patch_outputs).squeeze(-1)  # [B, L]

        # 异常类型分类
        anomaly_logits = self.anomaly_type_classifier(patch_outputs)  # [B, L, 4]
        anomaly_types = torch.argmax(anomaly_logits, dim=-1)  # [B, L]

        # 也可输出汇总分类
        if self.use_attn_pooling:
            query = self.cls_query.expand(B, -1, -1)
            pooled_out, attn_weights = self.pool_attention(query, outputs, outputs)
            self.last_attention_weights = attn_weights
            pooled_out = pooled_out.squeeze(1)
            pooled_out = self.pool_ln(pooled_out)
            self.last_pooled_feature = pooled_out
        else:
            outputs_t = outputs.transpose(1, 2)
            pooled = self.adaptive_pool(outputs_t).squeeze(-1)
            pooled = self.ln_proj(pooled)
            self.last_pooled_feature = pooled

        return {
            'anomaly_scores': anomaly_scores,       # [B, L]
            'anomaly_types': anomaly_types,          # [B, L]
            'anomaly_logits': anomaly_logits,        # [B, L, 4]
            'type_names': self.anomaly_type_names,
            'pooled_feature': self.last_pooled_feature,
        }

    # ---------- 辅助方法 ----------

    def get_all_gate_values(self):
        """获取所有 ParallelMambaAdapter 的 gate 值（兼容旧版）。"""
        gate_values = {}
        for name, module in self.gpt2.named_modules():
            if isinstance(module, ParallelMambaAdapter):
                gate_values[name] = module.get_gate_value()
        return gate_values

    def get_routing_weights(self):
        """获取所有 TimeMoELayer 的路由权重（MoE 可视化）。"""
        weights = {}
        for name, module in self.gpt2.named_modules():
            from models.moe import TimeMoELayer
            if isinstance(module, TimeMoELayer):
                weights[name] = module.get_routing_weights()
        return weights

    def get_load_balance_loss(self):
        """计算 MoE 负载均衡损失总和。"""
        total_loss = 0.0
        for name, module in self.gpt2.named_modules():
            from models.moe import TimeMoELayer
            if isinstance(module, TimeMoELayer):
                total_loss += module.get_load_balance_loss()
        return total_loss

    def get_freq_features(self):
        """获取频域特征（用于可视化分析）。"""
        if self.freq_embedding is not None:
            return self.freq_embedding.get_freq_features()
        return None

    def get_text_align_loss(self):
        """获取文本-时序跨模态对齐损失。"""
        if self.text_prompt is not None:
            return self.text_prompt.get_align_loss()
        return 0.0

    def get_text_cosine_sim(self):
        """获取文本-时序余弦相似度（用于监控对齐效果）。"""
        if self.text_prompt is not None:
            return self.text_prompt.get_cosine_sim()
        return 0.0
