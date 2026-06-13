# Tasks

## 阶段一：配置与基础设施（并行可完成的任务）

- [x] Task 1: 扩展 options.py 配置参数
  - [x] 新增 `--use_moe`、`--moe_top_k` 参数
  - [x] 新增 `--use_freq_embedding`、`--freq_method` 参数
  - [x] 新增 `--use_ss_lora`、`--ss_lora_rank` 参数
  - [x] 新增 `--use_text_prompt` 参数
  - [x] 扩展 `--task` 参数为 `classification`/`generation`/`anomaly_detection`

- [x] Task 2: 准备模块骨架文件
  - [x] 创建 `src/models/moe.py` 空模块骨架
  - [x] 创建 `src/models/freq_embedding.py` 空模块骨架
  - [x] 创建 `src/models/ss_lora.py` 空模块骨架
  - [x] 创建 `src/models/text_prompt.py` 空模块骨架

## 阶段二：高优先级模块（架构核心创新）

- [x] Task 3: 实现方向一 - TimeMoE 动态路由模块
  - [x] 实现 `Router` 类：输入 Patch 特征，输出路由概率
  - [x] 实现 `TimeMoELayer` 类：集成 Router + Mamba 专家 + GPT 专家
  - [x] 实现稀疏激活（仅计算被选专家的前向传播）
  - [x] 实现 `get_routing_weights()` 可视化方法
  - [x] 集成到 `gpt4ts.py` 中

- [x] Task 4: 实现方向三 - SS-LoRA 模块
  - [x] 实现 `SimpleSSM` 类：轻量级状态空间模型核心
  - [x] 实现 `SSLoRAModule` 类：Q/K/V 低秩 SSM 旁路
  - [x] 实现 `_apply_ss_lora_to_gpt2()` 函数：hook 方式注入 GPT2 Attention
  - [x] 参数量校验：SS-LoRA 使用 rank 低秩 + SimpleSSM，远小于完整 MambaBlock
  - [x] 集成到 `gpt4ts.py` 中

## 阶段三：中优先级模块（特征层面创新）

- [x] Task 5: 实现方向二 - 频域嵌入模块
  - [x] 实现 `FrequencyEmbedding` 类
  - [x] 实现 FFT 模式：FFT 分解 + 低频/高频分量分离
  - [x] 实现 Wavelet 模式：类小波卷积分解
  - [x] 低频分量 → Mamba 路径映射
  - [x] 高频分量 → 作为额外 Token 注入 GPT Attention
  - [x] 集成到 `gpt4ts.py` 的 forward 流程中

- [x] Task 6: 实现方向四 - 文本 Prompt 模块
  - [x] 实现 `TimeSeriesDescriptor` 类：将序列特征转化为自然语言
  - [x] 实现 `TextPromptEncoder` 类：GPT2 Tokenizer 编码文本
  - [x] 实现 `TextPromptManager` 类：整合描述器和编码器
  - [x] 集成到 `gpt4ts.py` 中

## 阶段四：低优先级模块（任务扩展）

- [x] Task 7: 实现方向五 - 生成与异常检测
  - [x] 实现因果生成 Decoder 结构（`_build_generation_head`）
  - [x] 实现概率预测：输出均值 + 方差
  - [x] 实现异常检测头：输出位置 + 类型 + 得分（`_build_anomaly_head`）
  - [x] 修改 `src/running.py` 添加 `GenerationRunner` 和 `AnomalyRunner`
  - [x] 修改 `src/models/loss.py` 添加 `GaussianNLLLoss` 和 `AnomalyDetectionLoss`

## 阶段五：集成与文档

- [x] Task 8: 主模型集成与兼容性保证
  - [x] 在 `gpt4ts.py` 的 `__init__` 中根据配置参数条件化初始化各模块
  - [x] 在 `gpt4ts.py` 的 `forward` 中集成各模块的数据流
  - [x] 确保所有新参数默认关闭，保留原有行为

- [x] Task 9: 添加示例脚本
  - [x] 添加 `scripts/run_moe.sh` - MoE 模式示例
  - [x] 添加 `scripts/run_freq_embedding.sh` - 频域嵌入示例
  - [x] 添加 `scripts/run_ss_lora.sh` - SS-LoRA 示例
  - [x] 添加 `scripts/run_text_prompt.sh` - 文本 Prompt 示例
  - [x] 添加 `scripts/run_all_innovations.sh` - 全功能示例

- [x] Task 10: 更新 README.md
  - [x] 更新项目概述（五个创新方向说明）
  - [x] 添加各模块的说明和配置参数表
  - [x] 添加使用示例
  - [x] 说明 UEA 数据集测试流程
  - [x] 说明向后兼容性

# Task Dependencies
- Task 5 依赖 Task 3（频域嵌入的低频分量需要路由给 Mamba 路径）
- Task 7 依赖 Task 3-6（生成/异常检测需基于完整的骨干网络）
- Task 8 依赖 Task 3-7（集成所有模块）
- Task 9, Task 10 依赖 Task 8（文档和脚本描述完整功能）
- Task 3, Task 4 可并行开发
- Task 1, Task 2 可并行开发
