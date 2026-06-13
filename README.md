# MOE-TSLM: 面向时间序列的五创新方向混合专家架构

基于 GPT4TS-Mamba2 扩展，在 UEA 时间序列分类数据集上集成五大创新方向：
TimeMoE 动态路由、Freq-FPT 频域嵌入、SS-LoRA 状态空间低秩适配、文本-时序跨模态对齐和多任务扩展。

## 核心创新

### 方向一：TimeMoE — 动态路由混合专家
将静态平行分支（GPT + Mamba）升级为动态路由。Router 学习判断每个时序 Patch 的模式特征：
- 长周期/平稳趋势 → Mamba 专家
- 突变/复杂模式 → GPT 专家

实现稀疏激活（top-k）、路由权重可视化和负载均衡。

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--use_moe` | 启用 MoE 动态路由 | False |
| `--moe_top_k` | 每个 token 激活的专家数 | 1 |

### 方向二：Freq-FPT — 频域-时域双模态对齐
将统计 Prompt 升级为频域嵌入，支持 FFT 和类小波两种分解方法：
- 低频全局趋势 → 注入 Mamba 路径
- 高频局部波动 → 作为额外 Token 注入 GPT Attention

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--use_freq_embedding` | 启用频域嵌入 | False |
| `--freq_method` | 分解方法：fft / wavelet | fft |

### 方向三：SS-LoRA — State-Space Low-Rank Adaptation
在冻结的 GPT Q/K/V 投影层旁路相加轻量级 SSM 模块。参数量远小于完整 MambaBlock（减少 50%+），保持因果记忆特性。

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--use_ss_lora` | 启用 SS-LoRA | False |
| `--ss_lora_rank` | 低秩维度 | 4 |

### 方向四：文本-时序跨模态对齐
轻量级描述器自动分析序列特征（趋势、周期性、方差），生成自然语言描述（如 "highly periodic time series with a rising trend"），通过 GPT2 Tokenizer 编码后作为前置 Token 输入。

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--use_text_prompt` | 启用文本 Prompt | False |

### 方向五：多任务扩展
扩展 `--task` 参数支持三种模式：
- `classification` — 时间序列分类（默认）
- `generation` — 自回归序列生成（概率预测，输出均值+方差）
- `anomaly_detection` — 可解释异常检测（输出位置、类型、得分）

## 项目结构

```
MOE-TSLM/
├── src/
│   ├── main.py                    # 训练/测试主流程（支持三种 task）
│   ├── options.py                 # 命令行参数（含 8 个新参数）
│   ├── running.py                 # 训练/评估 Runner（含 Generation/Anomaly）
│   ├── optimizers.py
│   └── models/
│       ├── gpt4ts.py              # 主模型（集成五大创新模块）
│       ├── moe.py                 # 方向一：Router + TimeMoELayer
│       ├── freq_embedding.py      # 方向二：FrequencyEmbedding
│       ├── ss_lora.py             # 方向三：SSLoRAModule + SimpleSSM
│       ├── text_prompt.py         # 方向四：TimeSeriesDescriptor + TextPromptManager
│       ├── mamba_simple.py        # 纯 PyTorch Mamba-2 实现
│       ├── embed.py               # 数据嵌入模块
│       ├── loss.py                # 损失函数（含 GaussianNLL + AnomalyDetection）
│       └── ts_transformer.py
├── scripts/                       # 示例脚本
│   ├── run_moe.sh                 # MoE 模式示例
│   ├── run_freq_embedding.sh      # 频域嵌入示例
│   ├── run_ss_lora.sh             # SS-LoRA 示例
│   ├── run_text_prompt.sh         # 文本 Prompt 示例
│   ├── run_all_innovations.sh     # 全功能示例
│   └── *.sh                       # UEA 数据集脚本
└── README.md
```

## 快速开始

### 环境要求
```
pip install torch einops transformers scikit-learn tqdm numpy pandas
# 可选：pip install mamba-ssm  # CUDA 加速版 Mamba2
```

### 基准训练（原始行为）
```bash
bash scripts/Cricket.sh
```

### 启用 MoE 动态路由
```bash
bash scripts/run_moe.sh
```

### 启用频域嵌入
```bash
bash scripts/run_freq_embedding.sh
```

### 启用 SS-LoRA
```bash
bash scripts/run_ss_lora.sh
```

### 启用文本 Prompt
```bash
bash scripts/run_text_prompt.sh
```

### 启用全功能
```bash
bash scripts/run_all_innovations.sh
```

## UEA 数据集

项目主要针对 UEA 时间序列分类数据集进行测试，包含以下常用数据集：

| 数据集 | 类型 | 序列长度 | 类别数 |
|--------|------|----------|--------|
| Cricket | 运动 | ~1200 | 12 |
| ArticularyWordRecognition | 语音 | ~144 | 25 |
| Handwriting | 手写 | ~152 | 26 |
| Heartbeat | 医疗 | ~405 | 2 |
| SelfRegulationSCP1 | 脑电 | ~896 | 2 |
| Epilepsy | 脑电 | ~207 | 4 |
| NATOPS | 运动 | ~51 | 6 |

## 向后兼容性

所有新参数默认关闭。不指定任何新参数时，模型行为与原始 GPT4TS-Mamba2 完全一致：

```bash
python -u src/main.py --task classification --d_model 768 ...
```

## 配置参数清单

### 新增参数
| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--use_moe` | flag | False | 启用 TimeMoE 动态路由 |
| `--moe_top_k` | int | 1 | MoE 每 token 激活专家数 |
| `--use_freq_embedding` | flag | False | 启用频域嵌入 |
| `--freq_method` | choice | fft | 频域方法：fft/wavelet |
| `--use_ss_lora` | flag | False | 启用 SS-LoRA |
| `--ss_lora_rank` | int | 4 | SS-LoRA 低秩维度 |
| `--use_text_prompt` | flag | False | 启用文本 Prompt |
| `--task` | choice | classification | 扩展支持 generation/anomaly_detection |

### 原有参数（保留）
`--patch_size`, `--stride`, `--gpt_layers`, `--num_mamba_layers`, `--no_stat_prompt`, `--no_attn_pooling`, `--no_pretrained`, `--d_model`, `--batch_size`, `--epochs`, `--lr`, `--dropout` 等。
