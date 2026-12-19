# Hands-on Triton and TLE

[简体中文](README.md) · **English**　|　[What is TLE?](#tle) · [Lesson index](#lessons) · [Setup](#setup)

Which elements does a Triton program read and write? How much faster can Softmax run when five kernels become one? Explore these questions in **26 Jupyter notebooks** that pair small, traceable examples with GPU benchmarks. The course assumes familiarity with Python and PyTorch.

**The notebooks, exercises, and figure labels are in Simplified Chinese.** This English guide covers the learning paths, setup, and all 26 lessons.

## Project highlights

- **Trace individual programs.** Nine lessons include an interactive TritonViz viewer. In Vector Add, change the block size from 4 to 8 and watch which indices the same `pid` handles and which accesses the tail mask suppresses.
- **Measure the trade-offs.** Ten lessons include recorded CUDA timings. Compare the speedup from fusing Softmax with a Persistent Matmul configuration where the persistent schedule actually took longer.
- **Test edge cases.** Each lesson has two exercises, for 52 in total, with self-checks and collapsible solutions. Try handling all-negative Softmax inputs or an MoE expert that receives no tokens.
- **Explore multi-GPU communication on a CPU.** Follow shards as simulated ranks exchange, reduce, and reorder data. Then inspect the linked FlagTree TLE code to see where the native implementation needs synchronization.

<a id="tle"></a>

## What is Triton TLE?

**TLE (Triton Language Extensions) is a set of extensions to Triton developed in FlagTree.** A typical Triton kernel uses `tl.load`, `tl.dot`, and `tl.store` to describe how one program reads, processes, and writes a tile. When thread blocks or GPUs cooperate, TLE lets you specify where data lives, who can access it, and when a buffer is ready to read or reuse.

Consider **C = A × B**. Two thread blocks (CTAs) computing the same rows of C but different columns need the same tile of A. In the baseline, both CTAs load it from global memory. In the TLE Cluster GEMM example, CTA 0 stages the tile in shared memory. After synchronization, both CTAs access that copy through `tle.remote`. This saves redundant loads at the cost of synchronization and remote access. Count the saved reads in the [Cluster GEMM lesson](tutorials/tle/04-cluster-gemm-zh.ipynb), then follow the data through the [native kernel](https://github.com/flagos-ai/FlagTree/blob/6efe5a03e5053fa273c181ad2b961d042175936d/python/tutorials/tle/04-cluster-gemm.py#L138-L187).

| Question | What to look for in the upstream code | Lesson |
| --- | --- | --- |
| How can a producer load the next KV tile without overwriting data still in use? | With `tle.pipe`, the producer commits a stage and consumers release it when finished. | [Sparse MLA](tutorials/tle/deepseek_v32/02-sparse-mla-zh.ipynb) |
| How does a shard reach the correct position on another GPU? | `tle.shard_id` identifies the source shard and `tle.remote` returns a pointer on the destination GPU. | [Intra-node AllGather](tutorials/tle/05-intra-node-allgather-zh.ipynb) |
| How can a Triton kernel call an existing CUDA function? | `tle_raw.call_smem` passes tiles in shared memory to an external function. | [Raw CUDA](tutorials/tle/raw/cuda/03-matrix-multiplication-smem-defered-zh.ipynb) |

**Running these examples.** The four lessons above use CPU models to illustrate data movement and check results. To run the native TLE kernels, use a separate FlagTree environment built for your hardware.

FlagTree groups these extensions into three layers. **TLE-Lite** adds lightweight hints to existing kernels, **TLE-Struct** provides structured operations for specific hardware families, and **TLE-Raw** integrates low-level code such as CUDA. See the [FlagTree TLE architecture guide](https://github.com/flagos-ai/FlagTree/blob/main/tle.md).

## Where to start

- **New to Triton?** Start with [Vector Add](tutorials/01-vector-add-zh.ipynb) for program IDs and masks. Then trace intermediate tensors in [Fused Softmax](tutorials/02-fused-softmax-zh.ipynb).
- **Interested in scheduling?** Follow [Tiled Matrix Multiplication](tutorials/03-matrix-multiplication-zh.ipynb), [Grouped GEMM](tutorials/08-grouped-gemm-zh.ipynb), and [Persistent Matmul](tutorials/09-persistent-matmul-zh.ipynb).
- **Studying collectives?** Simulate [AllGather](tutorials/tle/05-intra-node-allgather-zh.ipynb) and [Reduce-Scatter](tutorials/tle/07-intra-node-reduce-scatter-zh.ipynb) on a CPU before exploring [GEMM with Reduce-Scatter](tutorials/tle/09-inter-node-gemm-reduce-scatter-zh.ipynb).

## Follow one row through Softmax

The figure shows a 3 × 5 FP32 matrix. In stage ③, the kernel writes the exponentials. Stages ④ and ⑤ read them back to compute the sum and normalize the row. In the bottom-right panel, the fused kernel keeps those intermediate values inside one program. The colored cells show the second row (`pid=1`), while the bars count accesses across the entire matrix.

![TritonViz Softmax trace. Blue cells are reads, green cells are writes, and gray crosses mark masked positions.](assets/softmax-trace.png)

Logical memory traffic drops from **528 bytes to 120 bytes** in this small example. On a larger 4096 × 781 input, the recorded median times on an RTX 4080 Laptop GPU were **143.87 µs** for five kernels and **73.73 µs** for the fused kernel, a **1.95× speedup**. Change the column count in the [Softmax experiment](tutorials/02-fused-softmax-zh.ipynb) to see how row width affects the result.

<a id="setup"></a>

## Setup

You can read the saved outputs on GitHub. To run the exercises, explore traces, or collect new timings, open the notebooks in JupyterLab. These commands target Linux x86-64 or Ubuntu under WSL2, with [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. GPU compilation also requires GCC and a working NVIDIA driver.

```bash
git clone https://github.com/marenubium254/triton-tle-notebooks-zh.git
cd triton-tle-notebooks-zh
uv venv --managed-python --python 3.12 .venv
source .venv/bin/activate
```

Choose **one** PyTorch command for your hardware.

```bash
# NVIDIA GPU, tested with the CUDA 12.8 build
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128

# CPU only, for small examples and interpreter traces
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
```

Install the course dependencies, then open the local JupyterLab URL printed in your terminal.

```bash
uv pip install -r requirements.txt
python -m jupyterlab --no-browser
```

- **Exercises.** Run the cells in order. Replace `___` or `None` and set the relevant `CHECK` flag to `True` where present. Expand the solutions at the end of the lesson to compare answers.
- **TritonViz.** Inspect the inline output, then set `OPEN_WEB_VIEWER` to `True` and run the cell. Open its link in a local browser. To change stages, rerun that cell and refresh the page. Shutting down the notebook kernel stops the viewer.
- **GPU benchmarks.** Check `nvidia-smi` and confirm that `torch.cuda.is_available()` returns `True`. If interpreter mode is enabled, run `unset TRITON_INTERPRET` before starting JupyterLab. The saved timings come from an RTX 4080 Laptop GPU under WSL2.
- **Native TLE experiments.** Run the linked upstream scripts from the corresponding FlagTree source directory in a separate environment. Cluster, multi-node, and NVSHMEM lessons use single-process simulations. Native execution depends on the GPU architecture, build options, and communication runtime.

<a id="lessons"></a>

## Lesson index

**Trace** opens TritonViz. **Benchmark** compares CUDA timings. **Model** runs a numerical, indexing, or communication example on the CPU. Some lessons simplify the original kernels. Each notebook describes the precision, input sizes, and comparison conditions.

### Triton fundamentals and optimization

| Lesson | Focus | Activities |
| --- | --- | --- |
| [Vector Add](tutorials/01-vector-add-zh.ipynb) | Tiling, offsets, and tail masks | Trace, benchmark |
| [Fused Softmax](tutorials/02-fused-softmax-zh.ipynb) | Row reductions and memory traffic | Trace, benchmark |
| [Matrix Multiplication](tutorials/03-matrix-multiplication-zh.ipynb) | Tile reuse within groups and boundary handling | Trace, benchmark |
| [Low-Memory Dropout](tutorials/04-low-memory-dropout-zh.ipynb) | Storing a mask versus regenerating it | Trace, benchmark |
| [Layer Norm](tutorials/05-layer-norm-zh.ipynb) | Row statistics and backpropagation | Trace, benchmark |
| [Fused Attention](tutorials/06-fused-attention-zh.ipynb) | Online normalization and causal masks | Trace, benchmark |
| [External Functions](tutorials/07-extern-functions-zh.ipynb) | Accuracy and latency | Trace, benchmark |
| [Grouped GEMM](tutorials/08-grouped-gemm-zh.ipynb) | Scheduling multiple matrix products | Scheduling model, benchmark |
| [Persistent Matmul](tutorials/09-persistent-matmul-zh.ipynb) | Assigning multiple tiles per program | Trace, benchmark |
| [Block-Scaled Matmul](tutorials/10-block-scaled-matmul-zh.ipynb) | Per-block scale factors | Model |
| [Programmatic Dependent Launch](tutorials/11-programmatic-dependent-launch-zh.ipynb) | Launch timing and data dependencies | Model |
| [Inverse RoPE and FP8](tutorials/12-fused_inv_rope_fp8_quant_reorder-zh.ipynb) | Rotation, quantization, and layout changes | Model |

### TLE operators and distributed communication

| Lesson | Focus | Activities |
| --- | --- | --- |
| [FFT](tutorials/tle/01-fft-zh.ipynb) | Butterfly pairs | Model |
| [MoE Alignment](tutorials/tle/02-moe_align_block_size-zh.ipynb) | Expert routing and padding | Model |
| [Top-K](tutorials/tle/03-topk-zh.ipynb) | Radix selection | Trace, benchmark |
| [Cluster GEMM](tutorials/tle/04-cluster-gemm-zh.ipynb) | Reusing A tiles across a cluster | Model |
| [Intra-node AllGather](tutorials/tle/05-intra-node-allgather-zh.ipynb) | Shard offsets | Model |
| [Inter-node AllGather](tutorials/tle/06-inter-node-allgather-zh.ipynb) | Relaying shards across nodes | Model |
| [Intra-node Reduce-Scatter](tutorials/tle/07-intra-node-reduce-scatter-zh.ipynb) | Destination shards | Model |
| [Inter-node Reduce-Scatter](tutorials/tle/08-inter-node-reduce-scatter-zh.ipynb) | Hierarchical partial sums | Model |
| [GEMM and Reduce-Scatter](tutorials/tle/09-inter-node-gemm-reduce-scatter-zh.ipynb) | Partitioning the K dimension | Model |

### DeepSeek V3.2

| Lesson | Focus | Activities |
| --- | --- | --- |
| [Top-K Selector](tutorials/tle/deepseek_v32/01-topk_selector-zh.ipynb) | Indices within a valid window | Model |
| [Sparse MLA](tutorials/tle/deepseek_v32/02-sparse-mla-zh.ipynb) | Sparse KV access | Model |

### Raw interfaces

| Lesson | Focus | Activities |
| --- | --- | --- |
| [Raw CUDA](tutorials/tle/raw/cuda/03-matrix-multiplication-smem-defered-zh.ipynb) | Shared memory interfaces | Model |
| [Raw MLIR](tutorials/tle/raw/mlir/01-vector-add-defered-zh.ipynb) | Calling conventions | Model |
| [Raw NVSHMEM](tutorials/tle/raw/nvshmem/01-simple-shift/simple-shift-zh.ipynb) | Signals and epochs | Model |

## Acknowledgments

These lessons adapt examples from [Triton](https://github.com/triton-lang/triton/tree/main/python/tutorials) and [FlagTree](https://github.com/flagos-ai/FlagTree/tree/6efe5a03e5053fa273c181ad2b961d042175936d/python/tutorials). [Triton Puzzles](https://github.com/srush/Triton-Puzzles) inspired the exercises. The memory traces use [TritonViz 3.0](https://pypi.org/project/triton-viz/3.0/). See the [third-party notices](THIRD_PARTY_NOTICES.md) for upstream copyrights and license terms.
