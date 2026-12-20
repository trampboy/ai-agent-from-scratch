# 小模型训练学习计划

路线确认日期：2026-10-05；三本教材学习安排修订日期：2026-10-10。当前阶段：P2 进行中；[16](exercises/16_char_tokenizer.py)–[18](exercises/18_lm_loss_eval.py) 代码已通过，[19](exercises/19_pretrain_loop.py)–[21](exercises/21_decode_and_hparams.py) 待补全。P1.4 代码实践已通过。P1.1–P1.3（04–11）已通过。P0 基础训练循环代码实践已通过，独立概念解释仍待验收。P1.2 从线性模型到 nn.Module 的口头验收仍待补。

本计划用于学习模型训练全过程，并逐步把自己训练的小模型接入当前 Agent。主线是自己实现微型 GPT、从随机权重预训练、监督微调和工具调用；完成后，再使用已有的 Qwen 权重做对照实验。GAIA 是后续应用与评测目标，不承诺教学模型能够全面替代当前 DeepSeek 服务。

按两个里程碑安排学习：P0–P3 掌握从数据、模型、损失到预训练与微调的训练过程；P4–P6 验证模型能否承担 Agent 中的具体任务，并学习如何改善实际效果。前一个里程碑看能否独立实现、解释和复现实验；后一个里程碑看留出任务上的调用与回答结果。掌握训练流程和获得可用的通用问答能力分别验收。

## 已确认的条件

- 目的：掌握基本训练技能，理解代码、数据和实验结果。
- 硬件：本机会话读取为 Apple M5、32GB 统一内存；尚未进行训练速度与内存实测。
- 成本：优先本机。先用小样本测通流程，遇到明确瓶颈后再估算云训练成本。
- 教材：已有《动手学深度学习（PyTorch 版）》《从零构建大模型》《动手构建大模型》。《从零构建大模型》以学习者本机持有的中文版 epub 为主读（2026-12-14 已按该书目录核对小节标题）；官方 GitHub 仅作配套代码。章节号如有版本差异，以该 epub 标题为准。不在仓库中记录本地书籍路径。
- 项目基础：已有 my_agent 教学实现；保持 scratch_agents 参考实现不变。
- 环境：已发现 uv、Python 3.13.7 和项目 .venv；训练练习使用下述独立环境。MPS 与 MLX 的可用性和性能尚未实测。
- 2026-10-08 建立独立 learning/.venv，安装 PyTorch 2.14.1、NumPy 2.5.3；CPU 自动求导与 SGD 已验证，未进行 GPU 训练实测。完整依赖版本保存在 learning/requirements.txt。



## 协作方式

每次只推进一个可验收的小任务：先说明目标和必要概念，由学习者动手实现或回答，再一起检查结果、定位错误并记录进度。优先给提示和解释；需要完整示例时再提供，避免直接代写整个学习项目。

完成任务必须有证据，例如代码、运行输出、实验记录或能独立解释的答案。阅读资料或运行成功本身不代表理解。每次验收后更新本文件的状态、问题与下一步。

后续从本文件恢复进度；不设置自动提醒或后台训练。训练代码使用独立目录与环境，具体依赖在开始代码练习时确认，避免影响当前 Agent 环境。默认不提交 Git、不下载大模型、不启动付费服务。

## 三本书的分工与阅读顺序

按阶段切换主读教材，每个小任务只指定一份主要阅读材料。先读必要概念，再由学习者实现最小练习、解释结果；验收后再进入下一项。基础知识在进入对应模型部件前主动检查，不能只等代码报错后再补。

- **《动手学深度学习》负责训练基础。** P0 与 P1.2 以它为主读教材：Tensor 与矩阵运算、导数与自动微分、线性模型、分类损失、多层感知机和模型层。P2 再读训练与验证、过拟合和优化器。使用 PyTorch 实现；数学以能解释和修改当前代码为深度要求。
- **《从零构建大模型》负责模型实现与训练主线。** 阅读以本机 epub 为准。先读第 1 章建立预训练、微调和生成的整体认识；P1 按第 2–4 章实现文本处理、注意力和 GPT，P2 按第 5 章训练，P3 按第 7 章做指令微调。附录 A 用于查 PyTorch 用法；第 6 章分类微调作为可选对照，不是问答与工具调用的前置关卡。
- **《动手构建大模型》负责应用设计与能力验收。** P3 开始选读第 3 章的评测与第 11 章的微调，P4 以第 4 章提示、第 10 章 Agent 为应用参考，P5 读第 11–12 章的 LoRA、部署与优化。将概念用于现有 my_agent；书中框架示例按需参考，具体 API 在实践时重新核对。

总体顺序：训练基础 → 文本样本 → 模型层与分类损失 → 注意力与 GPT → 预训练 → 指令微调 → 工具调用与评测 → 已有权重微调与部署对照。三本书交替服务于同一组练习，不同时从第一页读到最后一页。已完成的代码保留，只对尚未验收的理解补证据。

首轮暂缓《动手学深度学习》的 CNN、完整 RNN/LSTM、机器翻译和 BERT 专题；《动手构建大模型》的整套 LangChain/LlamaIndex 项目、进阶 RAG、多模态和 RLHF；《从零构建大模型》的可选扩展。RAG 在出现外部知识检索需求时再学，强化学习在 SFT 和评测已稳定后再讨论。这些内容不作为本轮训练与 Agent 接入的必修前置。

章节依据：[动手学深度学习官方目录](https://zh.d2l.ai/)、本机《从零构建大模型》epub + [官方配套代码](https://github.com/rasbt/LLMs-from-scratch)、[动手构建大模型原书官方目录](https://towardsai.com/academy/building-llms-for-production/)。配套代码需要运行时再检查依赖兼容性，不直接将三本书的完整依赖装入当前环境；也不把书籍文件提交进本仓库。

## P0 理解一次参数更新

状态：代码实践已通过，基础概念在后续练习中继续巩固。纯 Python 循环更新、PyTorch 自动求导和四样本训练已运行成功。用户已修正更新后损失的日志计算，50 步后 w≈3.999408，实际平均损失≈0.000002624302，未参与训练的 x=5 得到预测≈19.997042。日志处未使用 no_grad 不影响本练习数值正确性。

任务：结合已完成的 [第一次梯度练习](exercises/00-gradient.md) 与四样本训练，口头复核参数、梯度与更新的关系。能独立解释则继续 P1；不熟的概念用教材和原有代码补齐，不重新代写或重复整套练习。链式法则仍不清楚时再用 micrograd 的标量计算图辅助。

验收：

- [ ] 能手算一次参数更新，并解释参数增减的方向。
- [ ] 能说明反向传播和优化器分别做什么。
- [ ] 能解释为什么多个训练步之间通常需要清除梯度。
- [x] 用一个小例子将手算结果与自动求导结果比较。
- [x] 用纯 Python 实现重复参数更新，并运行检查预测值与损失的变化。

主读：《动手学深度学习》2.4 微积分、2.5 自动微分、3.1–3.3 线性回归；不清楚 Tensor 操作时读 2.1。结合已有代码，解释损失为什么依赖参数、梯度如何指示更新方向、backward 为什么累积梯度。参考：《从零构建大模型》附录 A；micrograd 教学按需使用。

补充实践：[多个样本训练练习](exercises/03_batch_training.py)。一次使用四个输入与目标，用平均平方误差作为损失，训练后检查未参与训练的 x=5。目标是理解向量 Tensor、逐元素运算、平均损失以及训练和检查的区别；这是已知简单线性关系上的学习实验，不作为复杂任务泛化能力的证据。

P0 练习与阅读对照（文件头也有链接）：

| 练习 | 主读 | 补充 / API |
|------|------|------------|
| [00](exercises/00-gradient.md) | [d2l 2.4](https://zh.d2l.ai/chapter_preliminaries/calculus.html)、[2.5](https://zh.d2l.ai/chapter_preliminaries/autograd.html)、[3.1–3.3](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html) | 附录 A；[micrograd](https://github.com/karpathy/micrograd) |
| [01](exercises/01_gradient_descent.py) | [d2l 3.1–3.2 从零实现](https://zh.d2l.ai/chapter_linear-networks/linear-regression-scratch.html) | [2.4 微积分](https://zh.d2l.ai/chapter_preliminaries/calculus.html) |
| [02](exercises/02_autograd.py) | [d2l 2.5](https://zh.d2l.ai/chapter_preliminaries/autograd.html)；[Autograd 教程](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) | [backward](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html) / [zero_grad](https://docs.pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html) |
| [03](exercises/03_batch_training.py) | [d2l 3.1–3.3](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html)（批量与平均损失） | [2.1](https://zh.d2l.ai/chapter_preliminaries/ndarray.html)；[mean](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.mean.html) / [no_grad](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html) |

## P1 实现微型 GPT

状态：P1.4 代码实践已通过；[04](exercises/04_text_tokens.py)–[15](exercises/15_gpt_model.py) 均已完成。P1.2 口头验收仍待补。

任务：按编号顺序推进；可一次做多份，但每份仍需运行通过并能口头解释。结构先满足本机调试，参数规模在实现时根据词表等配置计算。

1. **P1.1 文本到训练样本。** 主读《从零构建大模型》第 1–2 章；[04](exercises/04_text_tokens.py)、[05_sliding_windows.py](exercises/05_sliding_windows.py) 已完成。必要时参考《动手学深度学习》8.2–8.3。
2. **P1.2 补齐模型层与分类训练基础。** 主读《动手学深度学习》2.1、2.3、3.4、4.1、4.7、5.1–5.2。练习：[06](exercises/06_tensor_matmul.py)–[09_token_embedding.py](exercises/09_token_embedding.py) 已完成。CrossEntropyLoss 传入 logits，不要额外 softmax。
3. **P1.3 实现因果注意力。** 主读《从零构建大模型》第 3 章；查阅《动手学深度学习》10.3、10.5–10.6。练习：[10_causal_attention.py](exercises/10_causal_attention.py)、[11_multihead_attention.py](exercises/11_multihead_attention.py) 已完成。用户能说明拆头后缩放维度是 `head_dim`，以及 `transpose(1, 2)` 把形状变为 `(b, num_heads, seq, head_dim)`。
4. **P1.4 组装微型 GPT。** 主读《从零构建大模型》第 4 章。练习：[12_layer_norm.py](exercises/12_layer_norm.py)、[13_feedforward_gelu.py](exercises/13_feedforward_gelu.py)、[14_transformer_block.py](exercises/14_transformer_block.py)、[15_gpt_model.py](exercises/15_gpt_model.py)。先用小配置跑通前向与贪心生成，再统计参数量。

P1 练习与阅读对照（每份文件头也有链接；卡关先读「主读」）：

| 练习 | 主读 | 补充 / API |
|------|------|------------|
| [04](exercises/04_text_tokens.py) | 本机 epub：**1 章** + **2.2** 对文本进行分词、**2.3** 将分词转换为分词 ID（错位样本结合 **2.6**） | [d2l 8.2](https://zh.d2l.ai/chapter_recurrent-neural-networks/text-preprocessing.html)、[8.3](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-models-and-dataset.html)；暂缓 2.4/2.5 |
| [05](exercises/05_sliding_windows.py) | 本机 epub：**2.6** 使用滑动窗口进行数据采样；代码 [ch02](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch02) | [d2l 8.2](https://zh.d2l.ai/chapter_recurrent-neural-networks/text-preprocessing.html)、[8.3](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-models-and-dataset.html) |
| [06](exercises/06_tensor_matmul.py) | [d2l 2.1](https://zh.d2l.ai/chapter_preliminaries/ndarray.html)、[2.3](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html) | epub **附录 A**；[matmul](https://docs.pytorch.org/docs/stable/generated/torch.matmul.html) |
| [07](exercises/07_linear_module.py) | [d2l 5.1](https://zh.d2l.ai/chapter_deep-learning-computation/model-construction.html)、[5.2](https://zh.d2l.ai/chapter_deep-learning-computation/parameters.html) | [3.1–3.3](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html)；[nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) |
| [08](exercises/08_binary_classification.py) | [d2l 3.4](https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html)、[简洁实现](https://zh.d2l.ai/chapter_linear-networks/softmax-regression-concise.html) | [4.1 MLP](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp.html)；[CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) |
| [09](exercises/09_token_embedding.py) | 本机 epub：**2.1** 了解词嵌入、**2.7** 创建分词嵌入、**2.8** 编码词位置 | [d2l 10.6](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html)；[Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) |
| [10](exercises/10_causal_attention.py) | 本机 epub：**3.3–3.4** 自注意力、**3.5** 因果注意力（**3.5.1** 掩码、**3.5.3** 紧凑类） | [d2l 10.3](https://zh.d2l.ai/chapter_attention-mechanisms/attention-scoring-functions.html)、[10.6](https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html) |
| [11](exercises/11_multihead_attention.py) | 本机 epub：**3.6** 多头（重点 **3.6.2** 使用权重拆分实现多头注意力） | [d2l 10.5](https://zh.d2l.ai/chapter_attention-mechanisms/multi-head-attention.html)；`view`/`transpose` |
| [12](exercises/12_layer_norm.py) | 本机 epub：**4.1** 编码 LLM 架构、**4.2** 使用层归一化归一化激活函数 | [nn.LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) |
| [13](exercises/13_feedforward_gelu.py) | 本机 epub：**4.3** 实现带有 GELU 激活函数的前馈网络 | [d2l 4.1 MLP](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp.html) |
| [14](exercises/14_transformer_block.py) | 本机 epub：**4.4** 添加快捷连接、**4.5** 在 Transformer 块中连接注意力和线性层 | 复用 11–13 |
| [15](exercises/15_gpt_model.py) | 本机 epub：**4.6** 编码 GPT 模型、**4.7** 生成文本 | 小配置前向、贪心生成、参数量 |

验收：

- [x] 能解释输入 token、目标 token 的错位关系（字符级样本）；各层张量形状留到后续实现时验收。
- [ ] 能从简单线性模型过渡到 nn.Module、多参数与分类训练，解释 logits、交叉熵和 embedding 的作用。
- [x] 因果遮罩能阻止当前位置读取后面的 token（10、11 均用修改未来位置对照验证）。
- [x] 能执行前向计算和生成，并解释随机权重模型的输出局限。
- [x] 能统计参数量并说明主要参数来自哪些层。



## P2 从随机权重预训练

状态：进行中；[16](exercises/16_char_tokenizer.py)–[18](exercises/18_lm_loss_eval.py) 代码实践已通过。[19](exercises/19_pretrain_loop.py)–[21](exercises/21_decode_and_hparams.py) TODO 待补全。

任务：主读《从零构建大模型》第 5 章，使用来源明确、适合学习实验的少量文本训练 P1 模型。按源文档先划分训练与验证数据，再切分样本，避免重叠文本泄漏。先跑几十步测内存与速度，再决定规模；首个训练实验使用随机初始化权重，书中的已有权重加载部分留到对照阶段。

训练前确定分词器、词表和特殊 token，并检查后续问答与工具协议需要的字符能否编码。P3–P4 沿用相同的 token ID 映射；若确需扩词表，应作为单独的模型修改实验处理，不能直接重建映射后加载原权重。

训练前主读《动手学深度学习》4.4 模型选择、欠拟合和过拟合，结合代码掌握 model.train()/eval() 与不记录梯度的评估。训练中按需读 5.5 保存与加载、11.5 小批量随机梯度下降和 11.10 Adam；11.11 学习率调度与《从零构建大模型》附录 D 放在最小训练循环已验收后。先固定基线，再一次只改一个实验因素。

语料：`learning/data/p2_pretrain.txt`，本仓库自写教学文本，不是书籍摘录。共用模型实现见 `learning/tiny_gpt.py`。实验记录写在 `learning/experiments/p2_pretrain.md`。checkpoint 写到 `learning/checkpoints/`，不提交 Git。

P2 练习与阅读对照：

| 练习 | 主读 | 补充 / API |
|------|------|------------|
| [16](exercises/16_char_tokenizer.py) | 复习 **2.2 / 2.3**；特殊 token 对照 **2.4** | 冻结词表，覆盖工具协议字符 |
| [17](exercises/17_train_val_loader.py) | 本机 epub：**5.1.3** 计算训练集和验证集的损失；窗口对照 **2.6** | [d2l 4.4](https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html)；DataLoader |
| [18](exercises/18_lm_loss_eval.py) | 本机 epub：**5.1.1–5.1.3** 生成、损失、训练/验证损失 | CrossEntropyLoss；train/eval |
| [19](exercises/19_pretrain_loop.py) | 本机 epub：**5.2** 训练大语言模型 | [Adam](https://zh.d2l.ai/chapter_optimization/adam.html)；先跑几十步 |
| [20](exercises/20_checkpoint.py) | 本机 epub：**5.4** 使用 PyTorch 加载和保存模型权重；**5.5** 只了解不作业 | [d2l 5.5](https://zh.d2l.ai/chapter_deep-learning-computation/read-write.html) |
| [21](exercises/21_decode_and_hparams.py) | 本机 epub：**5.3** 控制随机性的解码策略 | 一次只改 lr 或 context_length |

验收：

- [ ] 实现训练、验证、保存和恢复；checkpoint 包含模型、优化器及训练进度等必要状态。
- [ ] 能解释训练模式与评估模式的区别；从 checkpoint 恢复并完成后续训练，核对进度和优化器状态已加载。
- [ ] 记录训练与验证 loss、token 数、训练时间、设备和配置。
- [ ] 比较固定提示词下的训练前后输出，能解释过拟合和验证 loss 的作用。
- [ ] 能独立修改学习率或上下文长度，并解释实验结果。

产出：自己的基础模型 checkpoint。规模小和训练少会限制能力，loss 下降不代表已经具备问答或 GAIA 能力。

## P3 对自己的模型做监督微调

状态：未开始。

任务：从 P2 的 checkpoint 继续训练，先用范围明确的简单问答和格式化输出数据做全参数 SFT，学习指令/对话模板和 loss mask。主读《从零构建大模型》第 7 章；第 6 章分类微调可用于帮助理解任务差异，但不替代生成式问答微调。书中从现成权重开始的示例在本阶段改为加载自己的 checkpoint。

数据制作前选读《动手构建大模型》第 3 章评测与第 11 章微调，先定义评分、训练/开发/留出划分，记录未微调基线，再训练和对照。先学习 LoRA 的目的与基本原理；附录 E 的低秩层实现可选，实际 LoRA 与全参数对比集中到 P5，避免把微型模型上的省内存优化作为工具调用前置。

验收：

- [ ] 明确本阶段从自己的预训练权重加载，而非重新随机初始化或加载 Qwen。
- [ ] 能解释哪些 token 参与 loss，以及原因。
- [ ] 同一题的改写归入同一数据分组，保留未见过的评测样本。
- [ ] 比较微调前后表现，区分格式正确与内容正确。
- [ ] 能解释 SFT 改变了什么，以及模型仍有哪些基础能力限制；能说明全参数微调与 LoRA 的基本区别。

若基础能力不足，先缩小任务范围并分析数据与预训练问题，不因微调效果差就直接进入强化学习。

## P4 让自己的模型调用工具

状态：未开始。

任务：主读《动手构建大模型》第 10 章 Agent，选读第 4 章提示与输出控制；把概念转化为 my_agent 中的消息、调用指令、执行与返回链路。工具调用训练数据和实验由本项目自行构造，不假定书中 Agent 示例已经包含这套训练流程。

先固定计算器调用协议和小型留出任务，用 P3 模型的提示方式跑未追加工具训练的基线，再训练单次调用，最后训练接收真实结果后回答。单次调用稳定后，才逐项扩展无需工具、错误恢复、文件或表格、多步调用。若自己的模型持续无法形成可靠调用，记录格式与能力错误、完成最小实验总结，再进入 P5 用已有权重验证相同协议；不靠扩大复杂任务或直接上强化学习解决。

训练轨迹包含用户问题、assistant 工具调用、实际 tool 返回和最终回答。工具由程序执行，模型生成调用指令。若使用教师模型辅助生成，必须核验执行结果；不把教师生成的虚构工具结果当作真实证据。

验收：

- [ ] 工具名称和参数可以被程序解析并执行。
- [ ] 对未见数字和表达方式进行评测，报告有效调用率与最终答案正确率。
- [ ] 加入工具错误样本，检查是否能修正参数或合理停止。
- [ ] 接入 my_agent，验证完整运行链路。

本阶段分开记录“训练与接入实验已完成”和“工具任务能力达标”。前者要求可复现的训练、评测和失败分析；后者必须有留出任务的实测结果。能力未达标时保留记录，可继续 P5 对照，不能把自己的小模型标记为可替代当前服务。



## P5 使用 Qwen 做对照实验

状态：未开始，在自己模型的 P0–P4 最小实验闭环完成后开始；不要求教学模型先通过通用问答或复杂工具任务。

任务：分别加载现成 Qwen 权重并在同类任务上评测与微调。此前讨论的候选是 Qwen3-0.6B 与 Qwen3-4B-Instruct-2507，实施前重新核实工具链兼容性。二者是分别训练的模型，不是把 0.6B 扩展为 4B。

主读《动手构建大模型》第 11 章的 SFT/LoRA 和第 12 章部署与优化；用《从零构建大模型》附录 E 理解低秩参数。先在适合本机的小模型上完成 LoRA，再决定是否做可承受的全参数对照或更大模型实验。量化单独学习，并区分推理量化与量化基础权重上的适配器训练；不照搬书中云 GPU 配置。

Mac 实践候选为 MLX-LM 的 LoRA 或 QLoRA；具体配置由小规模内存实测决定。与自己的模型比较时，保持任务、数据划分、工具和评测规则一致，并注明参数量和既有预训练资源不同，不能将结果差异只归因于微调方法。

验收：

- [ ] 比较自己模型、未微调 Qwen、微调 Qwen 和当前 DeepSeek 基线。
- [ ] 记录成功率、调用格式错误、循环或超步数、耗时和实际费用。
- [ ] 用错误案例解释基础模型能力和任务微调各自的作用。
- [ ] 能说明全参数微调、LoRA 和量化的区别，记录可训练参数量、内存与耗时；比较时注明训练配置差异。



## P6 尝试 GAIA 子集

状态：未开始。

任务：从 GAIA Level 1 中选择适合当前工具的任务进行评测，图像与音频等能力单独注明。GAIA 官方划分为 validation 与 test，不把公开答案的 validation 误作常规训练集。

复用《动手构建大模型》第 3 章的评测思路和第 10 章的 Agent 概念，按 GAIA 官方规则组织任务。先在自建工具留出集上证明候选模型能工作，再尝试 GAIA；本阶段是应用能力检查，不以通读更多章节作为入场条件。

使用独立构造的同类任务训练；将用于调参的开发题与最终留出评测题分开。若特意训练 GAIA 原题来观察记忆现象，应单独标注，不能把原题得分当作泛化表现。

验收：

- [ ] 固定任务列表、模型标识、工具、步数预算和答案评分规则。
- [ ] 汇报正确题数与总题数，并保留失败轨迹和失败原因。
- [ ] 区分工具能力缺失、模型决策错误、资料不可获取和答案格式问题。
- [ ] 依据证据判断哪些任务可以由本地模型替代。



## 接入前需要处理的项目事项

以下是此前代码检查的记录，实施时需重新核对最新代码：

- my_agent/eval/gaia.py 的入口只配置计算器，输出模型标签写死，需支持可靠的多模型比较。
- my_agent/llm.py 保存的 config 未传入实际模型调用，接本地服务前需核实地址等配置与工具调用格式。
- 代码中的 deepseek/deepseek-chat 别名不足以证明服务端实际模型版本，正式实验时记录实际配置与可获得的版本信息。



## 资料

- 《从零构建大模型》：本机中文版 epub（主读正文，路径自备）；[官方配套代码](https://github.com/rasbt/LLMs-from-scratch)
- [动手构建大模型配套资料](https://towardsai.com/book)
- [动手学深度学习官方中文在线版](https://zh.d2l.ai/)：基础阶段主读教材，阅读和代码示例选择 PyTorch 实现。
- [Karpathy Neural Networks Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [micrograd 代码](https://github.com/karpathy/micrograd)
- [Hugging Face 监督微调课程](https://huggingface.co/learn/llm-course/chapter11/1)
- [MLX-LM 微调文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- [GAIA 官方数据说明](https://huggingface.co/datasets/gaia-benchmark/GAIA)

资料用途与候选模型来自 2026-10-04 会话的公开资料核对；具体 API 与依赖版本在动手时再次验证。

2026-10-10 重新核对三本书的官方目录或配套资料，按训练基础、模型训练、Agent 应用安排阶段主读教材。《动手构建大模型》章节参照 [Building LLMs for Production 官方目录](https://towardsai.com/academy/building-llms-for-production/)，不使用官网新书的目录替代。

## 进度记录

- 2026-10-05：用户确认从自己的微型 GPT 开始的学习路线；保存计划与 P0 练习。尚未安装训练依赖或执行训练。
- 2026-10-08：提交首轮答案。更新前的 6、36、−36 以及更新后的 w=2.36、预测=7.08 正确；新损失应为 24.2064。将 backward 解释为梯度下降，需纠正为计算梯度；step 根据梯度执行参数更新。尚未提交代码或完成 P0 验收。
- 2026-10-08：提交纯 Python 单步更新代码。原稿需将赋值分行、把 ^ 改为 **、统一 prev_value 拼写；助手运行修正版，得到 6、36、−36、2.36、7.08、24.2064。尚未完成自动求导对照。
- 2026-10-08：按用户要求创建可运行的 [Python 练习初始文件](exercises/01_gradient_descent.py)，已提供参数、初始结果和 10 次循环骨架，循环内留有 TODO，尚未完成更新逻辑。
- 2026-10-08：用户完成 01_gradient_descent.py，运行退出码为 0；10 次更新逐步降低损失，最终 w=3.725103937328079、预测=11.175311811984237、损失=0.6801106074527226。当前项目 .venv 未安装 PyTorch（通过模块查找检查）。
- 2026-10-08：用户正确判断循环内每轮重置 w=2.0 后，第 10 轮仍得到 w=2.36、预测=7.08、损失=24.2064；助手解释每轮重置会丢弃上一轮训练结果。创建 [自动求导练习](exercises/02_autograd.py)，保留梯度清除、反向传播和优化器更新三个 TODO。
- 同日验证：自动求导练习初始文件可运行，但三个 TODO 尚未补全。助手在独立验证代码中检查首步 backward 后 w=2、梯度=−36，并确认 10 次 SGD 更新与纯 Python 结果一致；不将助手的验证计作用户完成练习。
- 2026-10-08：用户完成 02_autograd.py 的三个 TODO，保持 num_steps=1；助手运行退出码为 0，得到预期梯度与参数更新结果。用户尚未提交该练习的 10 步对照或梯度清除实验。
- 2026-10-08：用户提交梯度清除对照输出，第二步 w 均为 2.36；不清除时 w.grad=−65.52，清除时为 −29.52。用户表示尚不理解原因，助手解释 backward 将本轮梯度加到原有 w.grad，−36+(−29.52)=−65.52。读取文件确认 zero_grad 已恢复。
- 2026-10-08：解释第三轮不清除梯度时，第二轮更新得到 w=3.0152，第三轮新梯度为 −17.7264，累计为 −83.2464。用户确认理解。创建 03_batch_training.py 的四样本训练骨架，尚未完成训练 TODO。
- 2026-10-08：用户完成 03_batch_training.py，助手运行退出码为 0。预测、均方误差、梯度清除、反向传播与参数更新均正确；最终 w=3.999408470673、x=5 预测=19.997042353363。发现更新后损失日志使用更新前的 prediction；第 50 步日志实际为约 0.000003632252，当前参数对应的损失应为约 0.000002624302。
- 2026-10-08：用户修正 03_batch_training.py 的更新后预测与损失，助手重新运行退出码为 0，日志数值正确；第 50 步平均损失约 0.000002624302。基础训练循环代码实践通过，进入文本数据学习。
- 同日创建 04_text_tokens.py 初始文件：使用字符级词表与整数 ID 演示编码、解码和下一个 token 样本。尚未完成 TODO；字符级方案用于教学，不表示通用大模型的 token 必须等于一个字符。
- 2026-10-10：用户补充持有《动手学深度学习（PyTorch 版）》。将其纳入基础补充教材并关联 P0–P2；本次只更新教材与阅读安排，不计作练习完成。当前继续 04_text_tokens.py，按需参考文本预处理与语言模型小节。
- 2026-10-10：按用户目标重新安排三本教材：主动补齐模型层与分类训练基础，将 P1 拆成四步；P3 引入数据与评测设计，P4 明确工具实验与能力验收，LoRA 实践集中到 P5。仅更新学习安排，未新增或代做后续练习。
- 2026-12-13：用户完成 04_text_tokens.py：用 enumerate 建双向映射，用列表推导编码，join 解码，切片构造错位样本；助手运行退出码为 0，可还原 hello world，输入/目标各 10 个 token。用户解释目标错位是为了知道对应的下一个 token。随后清理 TODO 与调试打印。
- 2026-12-13：创建 05_sliding_windows.py：在字符级编码上练习滑动窗口、固定 context_length、stride 与小批量形状；TODO 尚未补全。
- 2026-12-13：按用户要求一次创建练习包 06–11（张量乘法、线性层、二分类、embedding、单头因果注意力、多头注意力），便于批量完成；均保留 TODO，不代写实现。
- 2026-12-13：为 05–11 补充文件头阅读链接，并在 PLAN 增加练习与阅读对照表。
- 2026-12-13：为 00–04 同样补齐阅读链接与对照表。
- 2026-12-14：按中文版目录把《从零构建大模型》阅读细化到小节（如 2.2/2.3/2.6、3.5/3.6）。
- 2026-12-14：以本机中文版 epub 为主读并对齐小节标题；GitHub 仅作配套代码；仓库不记录也不提交本地书籍路径。
- 2026-12-14：用户完成 05_sliding_windows.py：滑动窗口 + stride 切出错位样本，转 LongTensor，取前 batch_size 行成小批量；助手运行退出码为 0，窗口数 6、形状 (6,4)/(2,4)。清理 TODO，补充 Python/torch 语法注释便于复读。
- 2026-12-14：用户完成 06_tensor_matmul.py：手算确认 (3,2)@(2,3)=(3,3)，广播加 bias，try/except 演示 x*w 形状不匹配与 x*x 逐元素乘；助手运行退出码为 0。清理 TODO 并补充 @/* /广播注释。
- 2026-12-14：用户完成 07_linear_module.py：nn.Parameter 注册 weight/bias，forward 为 x@W.T+b，copy_ 对齐 nn.Linear 后 allclose 为 True；清理调试打印与 TODO，补充 Module/Parameter 注释。
- 2026-12-16：用户完成 08_binary_classification.py：Sequential+CrossEntropy+SGD 训练两类点，loss 下降且准确率到 1，pred 与 y 一致；清理 TODO 并补充训练步/argmax 注释。
- 2026-12-19：用户完成 10_causal_attention.py 与 11_multihead_attention.py。助手运行退出码均为 0；10 输出 y.shape (1,4,8)、因果遮罩有效 True；11 输出 (2,5,12)、因果遮罩有效 True。11 首轮把缩放写成 √emb_dim，与 √head_dim 参考实现最大绝对差约 0.066；用户改为 √head_dim 后与参考实现 allclose，且 num_heads=1 时与单头+out_proj 一致。
- 2026-12-19：用户口头说明拆头后 d=head_dim，以及 transpose 把 (b, seq, num_heads, head_dim) 变为 (b, num_heads, seq, head_dim)。P1.3 通过。随后清理 11 的 TODO，并补充拆头、√head_dim、contiguous 与因果检查注释。
- 2026-12-19：创建 P1.4 练习包 12–15（LayerNorm、GELU 前馈、Transformer 块、微型 GPT 前向与贪心生成）。TODO 待学习者补全；未完成时应打印「待实现」。阅读小节已按本机 epub 目录核对。
- 2026-12-19：用户完成 12_layer_norm.py：nn.Parameter 注册 scale/shift，沿最后一维、keepdim=True、unbiased=False 求 mean/var，再做 (x-mean)/sqrt(var+eps) 与 scale*norm+shift。助手用 learning/.venv 运行退出码为 0；输出 shape (2,5,8)，与 nn.LayerNorm allclose 为 True，最大绝对差约 2.38e-7。token 均值 0，总体方差约 0.999988（因 eps 略小于 1）。随后清理 TODO，补充 Parameter、最后一维统计与 eps 注释。
- 2026-12-19：用户完成 13_feedforward_gelu.py：GELU tanh 近似公式正确，FeedForward 用 Sequential 串 Linear(emb→4*emb)、GELU、Linear(4*emb→emb)。助手用 learning/.venv 运行退出码为 0；GELU 与 FeedForward 输出 shape 均为 (2,5,8)，与 nn.GELU(approximate='tanh') allclose 为 True，最大绝对差 0。中间形状 (2,5,32)，参数量 552。改最后一个位置后前面位置输出不变；单 token 前向与批量中对应位置一致。用户写下「不会，前馈网络只改自己位置的特征」。随后清理 TODO，补充 GELU 公式、升维/降维与位置独立注释。
- 2026-12-19：用户完成 14_transformer_block.py：独立创建 att、ff、norm1、norm2；forward 按 Pre-LN 做注意力残差再做前馈残差，并返回块输出。首轮漏写 return，block(x) 得到 None；补上 return x 后，助手用 learning/.venv 运行退出码为 0。输入/输出 shape 均为 (2,5,12)，因果检查 True；改最后一个位置后前面位置最大绝对差 0.0，最后位置输出已变化。该配置参数量 1848。用户能说明第二段残差用的是注意力子层之后的 x，以及两个 LayerNorm 不能共用实例。随后清理 TODO，补充 Pre-LN、独立 LayerNorm 与因果检查注释。
- 2026-12-19：用户完成 15_gpt_model.py：按 cfg 创建 tok_emb、pos_emb、n_layers 个独立 TransformerBlock、final_norm 与无 bias 的 out_head；forward 用 torch.arange(seq) 做位置编码后相加，输出 logits (2,4,32)。generate_greedy 裁剪到 context_size、no_grad 前向、取最后位置 argmax 再拼回；count_parameters 累加 p.numel() 得到 7648，与手算一致。因果检查改为替换最后一个 token ID 后通过。用户手算参数分布，并写下生成结果仍是随机权重下的下一个 token、尚未学习更新权重。助手用 learning/.venv 运行退出码为 0；生成 [[1, 4, 7, 2, 24, 17, 0, 6]]；改最后 token 后前面位置 logits 最大绝对差 0.0。随后清理 TODO 与调试打印，补充 embedding、裁剪上下文与因果检查注释。
- 2026-12-19：创建 P2 练习包 16–21（字符级词表、训练/验证划分、语言模型损失、最小预训练循环、checkpoint、温度采样与超参数对照）。语料为自写教学文本 learning/data/p2_pretrain.txt。未完成时应打印「待实现」。第 5 章中文小节标题已按公开目录核对。
- 2026-12-19：用户完成 16_char_tokenizer.py：特殊 token 置顶，语料与必备字符取并集后排序建表；encode 用 in 判断，未知字符写入 unk_id。助手用 learning/.venv 运行退出码为 0；语料 1870 字，词表 642，原文可还原，🙂 编码为 unk，工具协议示例可编码。与参考词表及编码一致。用户写下词和 ID 一一对应，换词表后旧权重不能直接用。随后清理 TODO，补充并集、特殊 token 与 in 查表注释。
- 2026-12-20：用户完成 17_train_val_loader.py：按 0.9 先切训练/验证文本，再分别滑动窗口并转 LongTensor；Dataset 返回样本数与单条窗口，DataLoader 按 batch_size 组批。助手用 learning/.venv 运行退出码为 0；训练/验证文本 1683/187，窗口 (104,32)/(10,32)，训练 batch (4,32)，验证 batch 数 3；第一条验证窗口来自验证文本。用户写下先切窗再划分会让两边共享字符，验证集不再是未见文本。随后清理 TODO 与调试打印，补充先划分、窗口切片与 DataLoader 注释。
- 2026-12-20：用户完成 18_lm_loss_eval.py：前向得到 logits 后 flatten 成 (N, vocab) 与 (N,)，用 CrossEntropyLoss 计算下一个 token 交叉熵；评估时 eval + no_grad，对 batch loss 取平均，并恢复原来的 train/eval。助手用 learning/.venv 运行退出码为 0；词表 642，一个 batch loss 约 6.573，训练/验证 loss 约 6.651/6.602，接近 log(vocab_size)≈6.465。用户说明 eval 关闭随机丢弃、no_grad 不建计算图，以及训练/验证 loss 分别看训练材料和未见文本。随后清理 TODO，补充 flatten、评估模式与状态恢复注释。
- 下一步：完成 19_pretrain_loop.py，跑通最小预训练循环并观察训练 loss 下降；P1.2 口头验收和 P0 概念复核可在训练循环前后补上。
- 后续：在合适节点复核 P0 的参数与梯度、backward/step、梯度清除；概念不熟时读指定章节，不重新开启整本书通读。
- 待了解：学习者对导数、Python 类和 PyTorch 的熟悉程度，通过第一份练习及后续代码实践确认。

独立环境的恢复与运行命令（在项目根目录执行）：

```bash
uv venv learning/.venv --python python3
uv pip install --python learning/.venv/bin/python -r learning/requirements.txt
learning/.venv/bin/python learning/exercises/05_sliding_windows.py
```

当前环境已经安装完成。练习包为 `05_sliding_windows.py` … `21_decode_and_hparams.py`，将文件名换成对应练习即可。自动求导概念参考 [PyTorch 官方教程](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)。
