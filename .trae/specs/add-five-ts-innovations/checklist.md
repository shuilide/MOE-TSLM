# Checklist

## 配置参数

- [x] `src/options.py` 中包含 `--use_moe` 参数（action='store_true'）
- [x] `src/options.py` 中包含 `--moe_top_k` 参数（int, default=1）
- [x] `src/options.py` 中包含 `--use_freq_embedding` 参数（action='store_true'）
- [x] `src/options.py` 中包含 `--freq_method` 参数（choices={'fft', 'wavelet'}, default='fft'）
- [x] `src/options.py` 中包含 `--use_ss_lora` 参数（action='store_true'）
- [x] `src/options.py` 中包含 `--ss_lora_rank` 参数（int, default=4）
- [x] `src/options.py` 中包含 `--use_text_prompt` 参数（action='store_true'）
- [x] `src/options.py` 中 `--task` 扩展为支持 'classification'/'generation'/'anomaly_detection'

## 方向一：TimeMoE

- [x] `src/models/moe.py` 文件存在且包含完整的 Router 和 TimeMoELayer 类
- [x] Router 模块接受 Patch 特征并输出路由概率
- [x] TimeMoELayer 实现稀疏激活（top-k 选择）
- [x] `get_routing_weights()` 方法可返回路由权重矩阵
- [x] TimeMoELayer 已集成到 `gpt4ts.py` 中（替代 ParallelMambaAdapter）
- [x] 配置 `--use_moe` 时启用 MoE 路由，未配置时使用原有平行分支

## 方向二：频域嵌入

- [x] `src/models/freq_embedding.py` 文件存在且包含 FrequencyEmbedding 类
- [x] FFT 模式正确分离低频和高频分量
- [x] Wavelet 模式正确分离低频和高频分量（类小波卷积实现）
- [x] 低频分量编码用于 Mamba 路径
- [x] 高频分量作为额外 Token 注入 GPT Attention
- [x] 频域嵌入已集成到 `gpt4ts.py` 的 forward 流程
- [x] 配置 `--use_freq_embedding` 时启用，未配置时使用原有统计 Prompt

## 方向三：SS-LoRA

- [x] `src/models/ss_lora.py` 文件存在且包含 SimpleSSM、SSLoRAModule 类
- [x] SSLoRAModule 通过 hook 方式旁路叠加到 GPT2 的 Q/K/V 投影层
- [x] SS-LoRA 参数量严格小于完整 MambaBlock（使用 rank=4 低秩 + 无卷积/门控）
- [x] `_apply_ss_lora_to_gpt2()` 函数注入到所有 GPT2 层的 Attention
- [x] SS-LoRA 已集成到 `gpt4ts.py` 中
- [x] 配置 `--use_ss_lora` 时启用，未配置时不影响原有权重

## 方向四：文本 Prompt

- [x] `src/models/text_prompt.py` 文件存在且包含 TimeSeriesDescriptor、TextPromptEncoder、TextPromptManager 类
- [x] TimeSeriesDescriptor 能生成有意义的自然语言描述（含趋势、周期性、方差）
- [x] 文本通过 GPT2 Tokenizer 正确编码为 Embedding
- [x] 文本 Embedding 正确作为前置 Token 与 Patch Token 拼接
- [x] 文本 Prompt 已集成到 `gpt4ts.py` 的 forward 流程
- [x] 配置 `--use_text_prompt` 时启用

## 方向五：生成与异常检测

- [x] `src/running.py` 包含 GenerationRunner（处理 (mean, logvar) 输出，GaussianNLL 损失）
- [x] `src/running.py` 包含 AnomalyRunner（处理 dict 输出，含 anomaly_scores）
- [x] `gpt4ts.py` 包含因果生成 Decoder 结构（`_build_generation_head`）
- [x] 概率预测输出均值 + 对数方差
- [x] 异常检测输出位置（score）、类型（Spike/Drift/LevelShift/Normal）和得分
- [x] 配置 `--task classification` 时行为与原有分类完全一致

## 向后兼容性

- [x] 所有新参数默认关闭，不启用时模型行为与原始 GPT4TS-Mamba2 一致
- [x] 原有分类训练流程（`--task classification`）不受影响
- [x] 原有 UEA 数据集脚本仍可正常运行（scripts/*.sh 未修改）

## 文档与脚本

- [x] `README.md` 已更新，包含五个创新方向说明
- [x] `scripts/run_moe.sh` 示例脚本存在
- [x] `scripts/run_freq_embedding.sh` 示例脚本存在
- [x] `scripts/run_ss_lora.sh` 示例脚本存在
- [x] `scripts/run_text_prompt.sh` 示例脚本存在
- [x] `scripts/run_all_innovations.sh` 示例脚本存在
