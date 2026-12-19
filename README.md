# substitute-1bit-596M

实验性 **1-bit 后训练量化（PTQ）** 模型，是 [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 的第三方衍生版本。

`substitute-1bit-596M` 对 Qwen3-0.6B 的权重做了极限 1-bit 符号量化与重打包，并在加载时把每个张量的缩放系数乘以 `0.5`。名称含义：

- `substitute`：贪心解码实测中最常出现的输出词；
- `1bit`：线性层与输入嵌入的存储精度；
- `596M`：唯一参数量的实际值，**596,049,920**（上游通常四舍五入称为 0.6B）。

本仓库的 `substitute-1bit-596M.npz` 是原实验产物 `qwen3_0.6b_1bit_nuclear.npz` 的原样副本，字节与 SHA-256 均未改变。

## 快速开始

需要 Python 3.10+，以及 `numpy`、`torch`、`transformers`。权重、配置与分词器都在仓库内，运行时不需要联网下载。

```bash
pip install -r requirements.txt

# 默认：Qwen3 聊天模板、factor=0.5、贪心解码、最多 32 token
python load_and_run.py

# 指定提示；没有可用 CUDA 时可加 --device cpu
python load_and_run.py --device cpu --prompt "你好，请用一句话介绍你自己。" --max-new-tokens 32
```

参考脚本直接读取同目录的权重和配置，可选参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--prompt` | `你好，请用一句话介绍你自己。` | 单轮用户提示 |
| `--max-new-tokens` | `32` | 最多生成的 token 数 |
| `--factor` | `0.5` | 解码时的缩放系数；`1.0` 对应未阻尼的 v1 行为 |
| `--temperature` | `0.0` | `0` 为贪心解码；大于 `0` 时启用 `top_p=0.9, top_k=50` 采样 |
| `--seed` | `0` | 采样随机种子 |
| `--device` | `auto` 或环境变量 `QWEN3_DEVICE` | `auto`、`cpu` 或 `cuda` |

内存或显存不足、显卡被占用时，建议先用 `--device cpu` 验证。

### 仓库文件

| 文件 | 用途 |
|---|---|
| `substitute-1bit-596M.npz` | 1-bit 打包检查点，74,841,897 字节 |
| `load_and_run.py` | 最小本地推理脚本，仅使用本仓库文件 |
| `requirements.txt` | 参考脚本的 Python 依赖 |
| `config.json`、`generation_config.json` | 上游 Qwen3-0.6B 配置的未修改副本 |
| `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt` | 上游分词器的未修改副本 |
| `LICENSE` | Apache License 2.0 全文（含上游 `Copyright 2024 Alibaba Cloud` 声明） |
| `.gitignore` | 忽略 `__pycache__`、虚拟环境等本地文件 |

## 模型发生了什么

### 基座

`Qwen3-0.6B` 是 dense 因果语言模型：28 层、隐藏维 1024、16 个查询头、8 个 KV 头、head dim 128、SwiGLU 中间维 3072、词表 151,936，输入嵌入与输出头 `lm_head` 共享权重。上游 BF16 权重约 1.14 GB（原实验记录为 1136.9 MB）。

### v1：1-bit 全局符号量化

原实验对全部 `nn.Linear` 权重和输入嵌入逐张量做符号量化：

- 每个张量存一个 FP32 缩放系数 `s`，每个元素只存 1 bit 符号位；
- 反量化时，bit 为 1 取 `+s`，为 0 取 `-s`，权重只有 `{-s, +s}` 两种取值；
- RMSNorm 权重不量化，保留为 FP16；
- `lm_head.weight` 与 `model.embed_tokens.weight` 共享同一份量化嵌入，不单独存储；
- 反量化到 `bfloat16` 后执行标准稠密 Transformer 计算。

这一步只做了后训练量化与重打包，没有继续训练或微调。

### v2：解码缩放阻尼（默认 `factor=0.5`）

1-bit 符号量化误差经过 28 层传播后，会使输出 logits 过于自信。v2 只改了一处：

> 加载 NPZ 时，取出每个张量保存的缩放 `s`，实际用于反量化的值改为 `s_eff = factor × s`，默认 `factor = 0.5`。重构图上的权重取值因此从 `±s` 变为 `±0.5s`。

所谓“零字节阻尼”是指**不增加或修改任何存储字节**：压缩文件仍然只保存 `s`，`0.5` 只在解码时乘上去。模型结构、参数量、文件大小都没变，也没有重新训练。同一份 NPZ 用 `factor=1.0` 加载即可复现 v1 行为；`substitute-1bit-596M` 特指 `factor=0.5` 的 v2 结果。

### 原实验记录的困惑度

以下 PPL 数值引自原实验 README，均在同一个固定测试句上测量，不是通用基准，本仓库没有重新计算全句 PPL：

> 我是一个人工智能助手，中国的首都是北京。小明有3个苹果，吃了1个，妈妈又给了他4个，现在他有6个苹果。

| 配置 | 存储是否变化 | 测试句 PPL | 原实验记录的输出倾向 |
|---|---:|---:|---|
| 上游 BF16 | — | 14.79 | 正常续写 |
| v1，`factor=1.0` | 原始缩放 | 446,920.3 | `order c c c` / `c order c c take take...` |
| `factor=0.7` | 无 | 76,579.3 | 介于两者之间 |
| **v2，`factor=0.5`（本模型）** | **无** | **74,738.3** | `substitute substitute...` |
| `factor=0.3` | 无 | 105,810.9 | 欠缩放，趋向随机猜测 |
| `factor=0.1` | 无 | 120,174.3 | 接近词表均匀随机 |

原实验结论：`factor=0.5` 把测试句 PPL 从约 44.7 万降到约 7.47 万，约为 v1 的 1/6；相对 BF16 基座仍高出三个数量级以上，模型不具备正常对话能力。

### 本仓库复现

使用本仓库 `load_and_run.py`，CPU（8 线程）、`factor=0.5`、贪心解码、`max_new_tokens=32`，输入「你好，请用一句话介绍你自己。」时，模型输出 32 个以空格分隔的 `substitute`（含前导空格共 352 个字符）并达到长度上限。这验证了权重格式、阻尼和贪心解码链路可复现；即使提示词是正常中文，模型仍不能给出有意义的回答。

## 参数量与存储

| 部分 | 参数量 | 存储类型 |
|---|---:|---|
| 输入嵌入（151,936 × 1,024，与 `lm_head` 共享） | 155,582,464 | 1-bit |
| 28 层 Transformer 权重 | 440,466,432 | 1-bit 线性层 + FP16 norm |
| 最终 RMSNorm | 1,024 | FP16 |
| **唯一参数合计** | **596,049,920（0.59604992 B）** | — |

- 1-bit 参数 595,984,384 个（99.989%），FP16 参数 65,536 个（0.011%，全部为 RMSNorm 缩放）。
- 若忽略权重共享、把 `lm_head` 再独立算一遍，名义元素数为 751,632,384；但检查点只存一份嵌入，实际唯一参数量是 596,049,920。

| 文件指标 | 数值 |
|---|---:|
| 检查点文件 | `substitute-1bit-596M.npz` |
| NPZ 大小 | 74,841,897 字节（约 74.84 MB / 71.38 MiB） |
| 张量有效负载 | 74,629,908 字节，310 个张量 |
| 平均有效位宽（仅张量负载） | 约 1.00166 bit/参数 |
| SHA-256 | `BEEF32FA5F4D855BB871051FB91ECD656DD4DE9ACC4B0537B11615312913929D` |

### NPZ 格式

- `__meta_json__`：JSON 元数据，记录 `base_model`、量化方法、`tied_lm_head` 及每个张量的名称、key、shape、`numel`、类型；
- 每个 1-bit 张量：`<key>__p` 为 `np.packbits` 打包的符号位（1 bit/元素），`<key>__s` 为长度为 1 的 FP32 逐张量缩放；
- 每个 FP16 norm 张量：`<key>__raw` 为原始 FP16 数值。

`load_and_run.py` 读取元数据后，将 1-bit 张量按 `bits → ±(scale × factor)` 反量化成 `bfloat16`，norm 由 FP16 加载后再转成 `bfloat16`；`lm_head.weight` 绑定到共享的嵌入权重。反量化按 8M bit 分块直接写入模型参数，避免构造第二份完整 `state_dict` 和过大的浮点临时数组。

### 运行时不是 1-bit 计算

“1-bit、596M、约 75 MB”描述的是**存储形式**。运行时权重全部重建为 `bfloat16` 稠密参数，再执行常规矩阵乘法：

- 不是 BitNet 式 1-bit 算子推理，也没有 1-bit 内核加速；
- 运行内存/显存按 BF16 稠密模型占用（权重约 1.2 GB，加上激活、KV cache 与框架开销），不是 75 MB；
- 压缩只降低磁盘与分发体积；加载时需要临时内存完成反量化。

## 能力边界

本模型是量化实验产物，以下均为预期现象：

- 不具备可靠的指令遵循、问答、推理、数学或写作能力；默认输出大量重复词、异常词或无关片段。
- 典型输出是连续的 `substitute`；原实验还记录过 `order`、`take`、`c c c` 等模式。更换中英文提示或算术题均不保证改善。
- 评估非常有限：原实验只报告了一个固定短句的 PPL，本仓库只复现了一条中文提示。采样温度提高只会改变胡言乱语的随机性，不会恢复被量化损失的能力。
- CPU/GPU、不同 Torch/Transformers 版本间的 `bfloat16` 舍入可能导致输出差异；贪心解码不保证跨硬件逐 token 一致。
- **不适用于**生产服务、事实查询、医疗/法律/金融建议、安全关键决策或任何需要可靠输出的场景。仅适合量化算法教学、压缩与打包实验、桌面客户端演示及反面样例研究。
- 只支持本仓库的 NPZ 检查点与 `load_and_run.py`，不能当作标准 Hugging Face `from_pretrained` 权重目录直接加载。

## 来源与许可

- 上游模型：[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)，许可证 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)。
- 相对于上游 BF16 权重的改动：全部线性层与输入嵌入做逐张量 1-bit 全局符号量化并位打包；RMSNorm 保留 FP16；重新打包为自定义 NPZ；加载时缩放系数乘 `0.5`。配置与分词器文件为上游未修改副本。
- 本仓库是第三方实验性衍生项目，不是 Qwen 官方发布。随附 [LICENSE](LICENSE) 为上游 Apache-2.0 全文（含 `Copyright 2024 Alibaba Cloud` 声明），修改部分及文档同样按 Apache-2.0 提供。

引用描述：

> substitute-1bit-596M: an experimental 1-bit post-training quantization derivative of Qwen3-0.6B with decode-time scale factor 0.5.
