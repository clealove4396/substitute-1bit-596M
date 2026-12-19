---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - qwen3
  - 1-bit-quantization
  - post-training-quantization
  - experimental
---

# substitute-1bit-596M

> 模型卡版本：v2 · 2026-12-19  
> 模型类型：实验性 1-bit 后训练量化（PTQ）模型，Qwen3-0.6B 的衍生作品

`substitute-1bit-596M` 是对 `Qwen/Qwen3-0.6B` 做极限 1-bit 量化、并把解码阶段权重缩放乘以 `0.5` 后得到的实验模型。名称拆分如下：

- `substitute`：实测贪心解码中最常出现的输出词；
- `1bit`：线性层与输入嵌入的存储精度；
- `596M`：模型唯一参数量的实际值，约 **596,049,920** 个参数（上游通常四舍五入称为 0.6B）。

本仓库发布的权重文件为 `substitute-1bit-596M.npz`，它是原实验产物 `qwen3_0.6b_1bit_nuclear.npz` 的原样副本（两者字节和 SHA-256 完全相同）。本文档是独立于客户端品牌的 v2 模型说明，只记录模型的来源、修改和实测事实。

## 1. 来源、修改与版权声明

- **上游模型**：[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)（Qwen Team）。上游模型卡标注的许可证为 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)。
- **配置文件与分词器**：本仓库根目录的 `config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt` 是上游文件的未修改副本，随模型一并分发。
- **修改声明（Apache-2.0 第 4(b) 条）**：相对于上游 Qwen3-0.6B 的 BF16 权重文件，本模型做了以下修改，并将结果另存为新的打包权重（原实验文件名为 `qwen3_0.6b_1bit_nuclear.npz`，本仓库发布名 `substitute-1bit-596M.npz`）：
  1. 对全部线性层权重和输入嵌入做逐张量的 1-bit 全局符号量化与位打包；
  2. 将归一化层权重保留为 FP16；
  3. 用自定义 NPZ 格式重新打包（不再是上游的 safetensors 文件）；
  4. 在加载权重时对每个张量的缩放系数应用 `factor=0.5` 的阻尼（详见第 2、3 节）。量化与阻尼均是相对于上游权重的实质性修改。
- **权利归属**：Qwen3-0.6B 原模型、配置与分词器的权利归原权利人所有。本模型是第三方实验性衍生作品，不是 Qwen 官方发布，也未获得 Qwen 官方背书。衍生修改部分与随附文档按 Apache-2.0 提供，完整许可证全文见同目录 [LICENSE](LICENSE)（取自上游仓库的 LICENSE，附录版权行为 `Copyright 2024 Alibaba Cloud`）。
- **商标说明**：Apache-2.0 不授予使用 `Qwen`、`Qwen3` 等上游商标作为产品名或暗示官方认可的权利。本模型使用独立名称 `substitute-1bit-596M`；文中提及 Qwen3-0.6B 仅用于客观说明来源。

## 2. 模型发生了什么

### 2.1 基座

上游 `Qwen3-0.6B` 是一个 dense 因果语言模型：28 层、隐藏维 1024、16 个查询头、8 个 KV 头、head dim 128、SwiGLU 中间维 3072、词表 151,936，输入嵌入与输出头 `lm_head` 共享权重。上游原始权重约为 1.14 GB（原实验记录为 1136.9 MB，BF16）。

### 2.2 第一次量化（v1：1-bit 全局符号量化）

原实验对 `nn.Linear` 的全部权重矩阵和输入嵌入逐张量做符号量化：

- 每个张量只存一个 FP32 缩放系数 `s` 和每个元素 1 bit 的符号位；
- 反量化时，bit 为 1 取 `+s`，为 0 取 `-s`，即权重只有 `{-s, +s}` 两种取值；
- 所有 RMSNorm 权重不量化，保留为 FP16；
- `lm_head.weight` 与 `model.embed_tokens.weight` 共享同一份量化嵌入，不单独存储；
- 反量化到 `bfloat16` 后执行标准稠密 Transformer 计算。

这一步只是后训练量化与重打包，没有继续训练或微调权重。

### 2.3 第二次调整（v2：解码缩放阻尼，默认 `factor=0.5`）

1-bit 符号量化的误差经过 28 层传播后，会使输出 logits 过于自信。v2 的改动只有一处：

> 加载 NPZ 时，取出每个张量存储的缩放 `s`，实际用于反量化的数值改为 `s_eff = factor × s`，默认 `factor = 0.5`。因此重构图上的权重取值从 `±s` 变为 `±0.5s`。

这被称为“零字节阻尼”，含义是**不增加或修改任何一个存储字节**：压缩文件仍只保存 `s`，而不是 `0.5s`；`0.5` 只在解码阶段乘上去。它不改变模型结构、参数量或文件大小，也没有重新训练。用同一份 NPZ、把加载参数改为 `factor=1.0` 即可复现 v1 的行为。

需要区分：`substitute-1bit-596M` 特指 **`factor=0.5` 的 v2 解码结果**；仅拿到同一个 `.npz` 但用 `factor=1.0` 解包，得到的是 v1 的行为。

### 2.4 原实验记录的困惑度变化

以下数值引自原实验 README，均在同一个固定测试句上测量，不是通用基准：

> 我是一个人工智能助手，中国的首都是北京。小明有3个苹果，吃了1个，妈妈又给了他4个，现在他有6个苹果。

| 配置 | 存储是否变化 | 测试句 PPL | 原实验记录的输出倾向 |
|---|---:|---:|---|
| 上游 BF16 | — | 14.79 | 正常续写 |
| v1，`factor=1.0` | 原始缩放 | 446,920.3 | `order c c c` / `c order c c take take...` |
| 阻尼 `factor=0.7` | 无 | 76,579.3 | 介于两者之间 |
| **v2，`factor=0.5`（本模型）** | **无** | **74,738.3** | `substitute substitute...` |
| 阻尼 `factor=0.3` | 无 | 105,810.9 | 欠缩放，趋向随机猜测 |
| 阻尼 `factor=0.1` | 无 | 120,174.3 | 接近词表均匀随机 |

原实验的结论是：`factor=0.5` 把困惑度从约 44.7 万降到约 7.47 万，约为 v1 的 1/6；但相对 BF16 基座仍高出三个数量级以上，模型依然不具备正常对话能力。本卡没有重新计算全句 PPL；上面 PPL 数值只作为原实验记录的转录。

### 2.5 本仓库的独立复现

在本仓库配套后端、CPU（8 线程）、`factor=0.5`、贪心解码、`max_new_tokens=32` 的设置下，输入：

> 你好，请用一句话介绍你自己。

模型输出 32 个 `substitute`（用空格分隔，共 352 个字符）并达到长度上限，与截图和原实验记录一致。这说明文件格式、量化、阻尼和贪心解码链路是可复现的；同时也说明即使提示词是正常中文，模型仍无法给出有意义的回答。

## 3. 权重规模与存储

### 3.1 参数量（按检查点元数据实算）

| 部分 | 参数量 | 存储类型 |
|---|---:|---|
| 输入嵌入（151,936 × 1,024，与 `lm_head` 共享） | 155,582,464 | 1-bit |
| 28 层 Transformer 权重 | 440,466,432 | 1-bit 线性层 + FP16 norm |
| 最终 RMSNorm | 1,024 | FP16 |
| **唯一参数合计** | **596,049,920（0.59604992 B）** | — |

- 1-bit 参数：595,984,384 个（99.989%）；
- FP16 参数：65,536 个（0.011%），全部是 RMSNorm 缩放；
- 如果忽略权重共享、把 `lm_head` 独立矩阵再算一遍，名义元素数为 751,632,384；但检查点只存一份嵌入，模型实际唯一参数量是 **596,049,920**。

### 3.2 文件与有效位宽

| 指标 | 数值 |
|---|---:|
| 检查点文件 | `substitute-1bit-596M.npz`（原实验文件名 `qwen3_0.6b_1bit_nuclear.npz`） |
| NPZ 字节数 | 74,841,897 字节（约 74.84 MB / 71.38 MiB） |
| 张量有效负载 | 74,629,908 字节 |
| 张量数量 | 310 |
| 每参数平均有效位宽（仅张量负载） | 约 1.00166 bit |
| SHA-256 | `BEEF32FA5F4D855BB871051FB91ECD656DD4DE9ACC4B0537B11615312913929D` |

本仓库中的 `substitute-1bit-596M.npz` 是原文件的原样副本，未重新编码或改写；权重内容与上述字节数和哈希一致。

### 3.3 包格式

NPZ 内包含：

- `__meta_json__`：JSON 元数据，记录 `base_model`、量化方法、`tied_lm_head` 及每个张量的信息（名称、key、shape、`numel`、类型）；
- 对每个 1-bit 张量：
  - `<key>__p`：`np.packbits` 打包的符号位（1 bit/元素）；
  - `<key>__s`：长度为 1 的 FP32 逐张量缩放；
- 对每个 FP16 norm 张量：
  - `<key>__raw`：原始 FP16 数值。

本仓库自带的最小参考运行器 `load_and_run.py` 采用与原始实验脚本相同的反量化数学：读取 `__meta_json__`，1-bit 张量按 `bits → ±(scale × factor)` 反量化成 `bfloat16`，norm 保持 FP16 加载后再转成 `bfloat16`；`lm_head.weight` 直接绑定到共享的嵌入权重。

### 3.4 推理时并不是 1-bit 计算

“1-bit”和“596M 仅约 75 MB”描述的是**存储形式**。运行时所有量化权重都会被解包、重建为 `bfloat16` 的稠密参数，再执行常规矩阵乘法；因此：

- 它不是 BitNet 式的 1-bit 算子推理，也没有 1-bit 内核加速；
- 运行时显存/内存按 BF16 稠密模型占用（权重约 1.2 GB，外加激活、KV cache 与框架开销），不是 75 MB；
- 压缩收益来自磁盘/分发体积；加载时需要额外的临时内存做反量化解码。

本仓库的参考运行器通过分块反量化直接写入模型参数，避免再构造第二份完整 `state_dict`；这不改变上述“运行时为 BF16 稠密计算”的事实。

## 4. 使用方式与默认配置

- **配套配置与分词器**：上游 Qwen3-0.6B 的原始文件，未修改，已放在本仓库根目录；加载时只读本地文件，不联网下载权重或配置。
- **参考运行器**：本仓库的 `load_and_run.py`，依赖见 `requirements.txt`（`numpy`、`torch`、`transformers`）。默认读取同目录的权重与配置，`factor=0.5`、贪心解码、`max_new_tokens=32`：

  ```powershell
  pip install -r requirements.txt
  python load_and_run.py

  # 指定提示、长度或强制 CPU
  $env:QWEN3_DEVICE = "cpu"
  python load_and_run.py --prompt "你好，请用一句话介绍你自己。" --max-new-tokens 32 --factor 0.5
  ```

- **聊天模板**：Qwen3 的 chat template，`add_generation_prompt=True`、`enable_thinking=False`。
- **解码**：参考脚本默认贪心解码（`do_sample=False`）、`max_new_tokens=32`；同一提示下输出是确定性的。若使用采样，只是从同一低质量分布里抽取不同的 token，不会恢复推理能力。
- **只支持本格式**：当前没有标准 Hugging Face `from_pretrained` 权重目录，只有 NPZ 打包检查点与自定义加载器；不能直接当作普通 Qwen3 safetensors 目录加载。

## 5. 能力边界与已知问题

本模型是量化实验产物，以下均是预期行为而非待修 Bug：

- 不具备可靠的指令遵循、问答、推理、数学或写作能力；默认输出大量重复词、异常词或与问题无关的片段。
- 典型输出是连续的 `substitute`；原实验还记录过 `order`、`take`、`c c c` 等模式。提示词换成中文、英文或算术题，均不保证改善。
- 样本极少且缺乏系统性基准：原实验只报告了一个固定短句上的 PPL；本卡只独立复现了一条中文提示，两者都不足以描述通用能力。
- CPU/GPU 或不同框架版本间的 bfloat16 舍入可能造成输出差异；贪心解码也不保证跨硬件逐 token 完全一致。
- 量化误差、缩放阻尼会改变输出分布，但不会凭空恢复被 1-bit 压掉的模型能力。
- **不适用于**生产服务、事实查询、医疗/法律/金融建议、安全关键决策或任何需要可靠输出的场景。适合的用途仅限量化算法教学、压缩/打包实验、桌面客户端工程演示和反面样例研究。

## 6. 许可与引用

- 上游模型：`Qwen/Qwen3-0.6B`，<https://huggingface.co/Qwen/Qwen3-0.6B>，Apache License 2.0。
- 许可证全文：见同目录 [LICENSE](LICENSE)（来自上游仓库，保留了 `Copyright 2024 Alibaba Cloud` 声明）。
- 本模型名称：`substitute-1bit-596M`。引用时建议描述为：*substitute-1bit-596M: an experimental 1-bit post-training quantization derivative of Qwen3-0.6B with decode-time scale factor 0.5.*
