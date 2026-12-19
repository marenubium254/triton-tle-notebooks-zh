# Triton 与 TLE 中文实战教程

用 26 份可运行的 Jupyter Notebook 学习 GPU 编程。每一课从小张量出发，跟踪数据读写或调度过程，最后用两道练习检查理解。适合熟悉 Python 和 PyTorch、第一次写 Triton kernel 的读者。

**从哪里开始**

- 第一次接触 Triton，可以从 [向量加法](tutorials/01-vector-add-zh.ipynb) 看 program 和 mask，再用 [融合 Softmax](tutorials/02-fused-softmax-zh.ipynb) 追踪中间张量。
- 想看矩阵计算的调度，可以依次读 [分块矩阵乘法](tutorials/03-matrix-multiplication-zh.ipynb)、[Grouped GEMM](tutorials/08-grouped-gemm-zh.ipynb) 和 [Persistent Matmul](tutorials/09-persistent-matmul-zh.ipynb)。
- 想理解多卡通信，可以先在 CPU 上模拟 [AllGather](tutorials/tle/05-intra-node-allgather-zh.ipynb) 与 [Reduce-Scatter](tutorials/tle/07-intra-node-reduce-scatter-zh.ipynb)，再看 [GEMM 如何与归约配合](tutorials/tle/09-inter-node-gemm-reduce-scatter-zh.ipynb)。

## 跟着一行数据看融合

下图选自第 2 课，输入为 3 × 5 的 FP32 矩阵。先找第 ③ 步写出的指数，再找第 ④、⑤ 步对它的读取。融合后，分子和分母在同一个 program 内完成计算。图中彩色格子为第 2 行（pid=1）的访问坐标，底部统计覆盖整个矩阵。

![TritonViz 记录的五个阶段与融合路径。蓝色读取，绿色写入，灰色叉号代表无效位置。](assets/softmax-trace.png)

五阶段的逻辑读写量为 528 字节，融合后为 120 字节。要比较运行时间，请看同一课末尾的大输入 GPU 实测。缓存、指令和 kernel 启动都会影响这个结果。

<a id="setup"></a>

## 安装与运行

GitHub 可以直接阅读已保存的结果。交互追踪、修改练习和重新计时需要启动 JupyterLab。以下命令适用于 Linux x86-64 或 Windows 的 WSL2 Ubuntu，使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.12。GPU 编译还需可用的 GCC 和 NVIDIA 驱动。

```bash
git clone https://github.com/marenubium254/triton-tle-notebooks-zh.git
cd triton-tle-notebooks-zh
uv venv --managed-python --python 3.12 .venv
source .venv/bin/activate
```

根据设备选择一条 PyTorch 安装命令。

```bash
# NVIDIA GPU，已验证 CUDA 12.8 版 PyTorch
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128

# 仅 CPU，适用于小样例和解释器追踪
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
```

继续安装课程依赖，然后在终端给出的本地地址打开 JupyterLab。

```bash
uv pip install -r requirements.txt
python -m jupyterlab --no-browser
```

- **练习**　按顺序运行，替换 `___` 或 `None`。有 `CHECK` 开关时把对应变量设为 `True`。答案折叠在每课末尾。
- **TritonViz**　先看内嵌图表，再将 `OPEN_WEB_VIEWER` 设为 `True`。用本机浏览器打开输出链接。切换阶段后重跑该单元并刷新网页。内核关闭时，本地服务随之结束。
- **GPU 计时**　运行 `nvidia-smi` 并确认 `torch.cuda.is_available()` 为真。启动前执行 `unset TRITON_INTERPRET` 可恢复 GPU 编译模式。保留的计时样例来自 WSL2 上的 RTX 4080 Laptop GPU。
- **TLE 原生复现**　各课链接到上游脚本，原生命令应在对应的 FlagTree 源码目录和独立环境中执行。集群、跨节点和 NVSHMEM 章节用单进程模型演示数据流。原生复现还取决于硬件架构、编译选项和通信运行时。

## 课程目录

“追踪”表示有 TritonViz 交互入口。“计时”表示含 CUDA 性能对照。“模型”表示可在 CPU 复现数学、索引或通信过程。部分课使用简化内核，具体精度、规模和对照条件见课内说明。

### Triton 基础与优化

| 课题 | 观察重点 | 运行内容 |
| --- | --- | --- |
| [向量加法](tutorials/01-vector-add-zh.ipynb) | 分块、offsets 与尾部 mask | 追踪、计时 |
| [融合 Softmax](tutorials/02-fused-softmax-zh.ipynb) | 行归约和访存量 | 追踪、计时 |
| [矩阵乘法](tutorials/03-matrix-multiplication-zh.ipynb) | 组内复用与尾块 | 追踪、计时 |
| [低内存 Dropout](tutorials/04-low-memory-dropout-zh.ipynb) | 存掩码还是重算 | 追踪、计时 |
| [Layer Norm](tutorials/05-layer-norm-zh.ipynb) | 统计量与反向传播 | 追踪、计时 |
| [融合 Attention](tutorials/06-fused-attention-zh.ipynb) | 在线归一化与因果掩码 | 追踪、计时 |
| [外部数学函数](tutorials/07-extern-functions-zh.ipynb) | 精度与耗时 | 追踪、计时 |
| [Grouped GEMM](tutorials/08-grouped-gemm-zh.ipynb) | 多问题调度 | 调度模型、计时 |
| [Persistent Matmul](tutorials/09-persistent-matmul-zh.ipynb) | 循环分配 tile | 追踪、计时 |
| [Block-Scaled Matmul](tutorials/10-block-scaled-matmul-zh.ipynb) | 分块尺度 | 模型 |
| [PDL](tutorials/11-programmatic-dependent-launch-zh.ipynb) | 启动时机与依赖 | 模型 |
| [Inverse RoPE 与 FP8](tutorials/12-fused_inv_rope_fp8_quant_reorder-zh.ipynb) | 旋转、量化与重排 | 模型 |

### TLE 算子与分布式通信

| 课题 | 观察重点 | 运行内容 |
| --- | --- | --- |
| [FFT](tutorials/tle/01-fft-zh.ipynb) | 蝴蝶伙伴 | 模型 |
| [MoE 对齐](tutorials/tle/02-moe_align_block_size-zh.ipynb) | 路由与填充 | 模型 |
| [Top-K](tutorials/tle/03-topk-zh.ipynb) | Radix 候选筛选 | 追踪、计时 |
| [Cluster GEMM](tutorials/tle/04-cluster-gemm-zh.ipynb) | 集群内 A 复用 | 模型 |
| [节点内 AllGather](tutorials/tle/05-intra-node-allgather-zh.ipynb) | 分片偏移 | 模型 |
| [跨节点 AllGather](tutorials/tle/06-inter-node-allgather-zh.ipynb) | 跨节点接力 | 模型 |
| [节点内 Reduce-Scatter](tutorials/tle/07-intra-node-reduce-scatter-zh.ipynb) | 目标分片 | 模型 |
| [跨节点 Reduce-Scatter](tutorials/tle/08-inter-node-reduce-scatter-zh.ipynb) | 分层部分和 | 模型 |
| [GEMM + Reduce-Scatter](tutorials/tle/09-inter-node-gemm-reduce-scatter-zh.ipynb) | 按 K 分片 | 模型 |

### DeepSeek V3.2

| 课题 | 观察重点 | 运行内容 |
| --- | --- | --- |
| [Top-K Selector](tutorials/tle/deepseek_v32/01-topk_selector-zh.ipynb) | 窗口内选址 | 模型 |
| [Sparse MLA](tutorials/tle/deepseek_v32/02-sparse-mla-zh.ipynb) | 稀疏 KV 读取 | 模型 |

### Raw 接口专题

| 课题 | 观察重点 | 运行内容 |
| --- | --- | --- |
| [Raw CUDA](tutorials/tle/raw/cuda/03-matrix-multiplication-smem-defered-zh.ipynb) | 共享内存接口 | 模型 |
| [Raw MLIR](tutorials/tle/raw/mlir/01-vector-add-defered-zh.ipynb) | 调用契约 | 模型 |
| [Raw NVSHMEM](tutorials/tle/raw/nvshmem/01-simple-shift/simple-shift-zh.ipynb) | 信号与轮次 | 模型 |

## 来源与致谢

课程改写自 [Triton](https://github.com/triton-lang/triton/tree/main/python/tutorials) 和 [FlagTree](https://github.com/flagos-ai/FlagTree/tree/6efe5a03e5053fa273c181ad2b961d042175936d/python/tutorials) 的教学示例，练习形式参考 [Triton Puzzles](https://github.com/srush/Triton-Puzzles)，访存追踪使用 [TritonViz 3.0](https://pypi.org/project/triton-viz/3.0/)。上游版权与许可见 [第三方声明](THIRD_PARTY_NOTICES.md)。
