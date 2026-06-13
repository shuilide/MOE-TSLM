# 时间序列分析五个创新方向 Spec

## Why
现有 GPT4TS-Mamba2 项目使用静态平行分支结构（GPT2 + Mamba2 适配器），缺乏对时序模式差异的自适应能力。需要引入动态路由 MoE、频域-时域双模态对齐、SS-LoRA、文本-时序跨模态对齐和可解释异常检测五大创新方向，提升模型在 UEA 数据集上的分类性能与可解释性。

## What Changes
- 新增 `src/models/moe.py` - 动态路由 MoE 模块（TimeMoE）
- 新增 `src/models/freq_embedding.py` - 频域嵌入模块（Freq-FPT）
- 新增 `src/models/ss_lora.py` - State-Space LoRA 模块
- 新增 `src/models/text_prompt.py` - 文本-时序跨模态模块
- 修改 `src/models/gpt4ts.py` - 主模型扩展，集成五个创新模块
- 修改 `src/options.py` - 新增 8 个配置参数
- 修改 `src/main.py` - 支持 classification/generation/anomaly_detection 三种任务类型
- 新增 `scripts/` 下的示例脚本
- 修改 `README.md` - 全面更新项目文档

## Impact
- Affected specs: 无（首次规格）
- Affected code: `src/models/gpt4ts.py`, `src/options.py`, `src/main.py`, `README.md`
- 新增模块全部通过配置参数控制，**不破坏现有功能**
- 保持与 GPT4TS-Mamba2 原有训练流程的兼容

---

## ADDED Requirements

### Requirement: 方向一 - 动态路由 MoE 架构（TimeMoE）
系统 SHALL 提供基于稀疏激活的混合专家路由机制，将静态平行分支替换为动态路由，让 Router 学习判断时序 Patch 的特征模式并分发给合适的专家。

#### Scenario: 启用 MoE 模式
- **WHEN** 配置 `--use_moe` 且设置 `--moe_top_k=1`
- **THEN** 每个 Patch 通过 Router 计算路由概率，选择 top-k 专家激活
- **THEN** 长周期/平稳趋势 Patch 优先路由给 Mamba 专家
- **THEN** 突变/复杂模式 Patch 优先路由给 GPT 专家

#### Scenario: 路由权重可视化
- **WHEN** 训练完成后调用 `model.get_routing_weights()` 
- **THEN** 返回每个时间片段对不同专家的路由权重矩阵

#### Scenario: 稀疏计算效率
- **WHEN** MoE 启用且 `moe_top_k` 小于专家总数
- **THEN** 仅计算被激活专家的前向传播（不计算未激活专家）

### Requirement: 方向二 - 频域-时域双模态对齐（Freq-FPT）
系统 SHALL 将统计特征 Prompt 升级为频域嵌入，支持 FFT 和小波变换两种方法，将时序分解为低频全局趋势和高频局部波动。

#### Scenario: FFT 频域嵌入
- **WHEN** 配置 `--use_freq_embedding --freq_method fft`
- **THEN** 对每个时序变量做 FFT，分离低频分量和高频分量
- **THEN** 低频分量嵌入送给 Mamba 路径处理状态转移
- **THEN** 高频分量作为额外 Token 拼接到 GPT Attention 输入

#### Scenario: Wavelet 频域嵌入
- **WHEN** 配置 `--use_freq_embedding --freq_method wavelet`
- **THEN** 使用离散小波变换分离低频和高频分量
- **THEN** 低频和高频分量分别路由到 Mamba 和 GPT 路径

#### Scenario: 频域嵌入与统计 Prompt 兼容
- **WHEN** 同时启用 `--use_freq_embedding` 和 `--no_stat_prompt`
- **THEN** 仅使用频域嵌入，不生成统计 Prompt
- **WHEN** 同时启用 `--use_freq_embedding`（且 `--no_stat_prompt` 为默认 false）
- **THEN** 频域嵌入与统计 Prompt 叠加使用

### Requirement: 方向三 - State-Space LoRA（SS-LoRA）
系统 SHALL 在冻结的 GPT Q/K/V 投影层上旁路相加轻量级 SSM 模块，参数量需远小于完整 MambaBlock（减少 50% 以上），保持因果记忆特性。

#### Scenario: 启用 SS-LoRA
- **WHEN** 配置 `--use_ss_lora --ss_lora_rank 4`
- **THEN** 在 GPT2 每层的 attention Q/K/V 投影上旁路低秩 SSM 模块
- **THEN** 参数量相比完整 MambaBlock 减少超过 50%
- **THEN** 不修改原始 GPT2 权重，仅训练旁路 SSM 参数

#### Scenario: SS-LoRA 与 Mamba 适配器协作
- **WHEN** 同时启用 `--use_ss_lora` 和 Mamba 适配器（默认）
- **THEN** SS-LoRA 在每层注入 SSM 特性，后 N 层额外使用 ParallelMambaAdapter

### Requirement: 方向四 - 文本-时序跨模态对齐
系统 SHALL 提供轻量级描述器将序列特征转化为自然语言 Prompt，使用 GPT2 Tokenizer 编码后作为前置 Token 输入。

#### Scenario: 文本 Prompt 生成
- **WHEN** 配置 `--use_text_prompt`
- **THEN** 描述器分析序列的周期、趋势、方差等特征，生成类似 "periodic time series with a rising trend and high variance" 的自然语言描述
- **THEN** 文本通过 GPT2 Tokenizer 编码为 Embedding
- **THEN** 文本 Embedding 作为前置 Token 与 Patch Token 拼接后输入 GPT

#### Scenario: Zero-shot 推理
- **WHEN** 使用文本 Prompt 进行推理
- **THEN** 模型可利用预训练 GPT2 的语言先验知识辅助分类

### Requirement: 方向五 - 可解释异常检测与序列生成
系统 SHALL 在 `--task` 参数中扩展支持 `generation` 和 `anomaly_detection` 模式，替换分类头为因果生成 Decoder，并输出异常位置和类型。

#### Scenario: 序列生成任务
- **WHEN** 配置 `--task generation`
- **THEN** 模型使用因果 Decoder 结构，输入历史序列，自回归生成未来时间步
- **THEN** 输出为概率预测（均值 + 方差）

#### Scenario: 异常检测任务
- **WHEN** 配置 `--task anomaly_detection`
- **THEN** 模型输出：异常位置（时间步索引）、异常类型（Spike/Drift/LevelShift）、异常得分
- **THEN** 可同时输出文本日志解释异常原因

---

## MODIFIED Requirements

### Requirement: 原有分类任务保持不变
- **WHEN** 不启用任何新增配置参数（默认值）
- **THEN** 模型行为与原始 GPT4TS-Mamba2 完全一致，确保向后兼容

### Requirement: options.py 参数扩展
系统 SHALL 在 `src/options.py` 中新增以下配置参数：
- `--use_moe` (action='store_true'): 启用 MoE 动态路由
- `--moe_top_k` (int, default=1): MoE 每个样本激活的专家数
- `--use_freq_embedding` (action='store_true'): 启用频域嵌入
- `--freq_method` (choices={'fft', 'wavelet'}, default='fft'): 频域分析方法
- `--use_ss_lora` (action='store_true'): 启用 SS-LoRA
- `--ss_lora_rank` (int, default=4): SS-LoRA 低秩维度
- `--use_text_prompt` (action='store_true'): 启用文本 Prompt
- `--task` (choices): 扩展为支持 'classification'/'generation'/'anomaly_detection'
