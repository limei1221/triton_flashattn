## Triton implementation of FlashAttention-2

### Setup
```bash
conda create -n triton_flashattn python=3.12 -y
pip install "torch==2.9.*" --index-url https://download.pytorch.org/whl/cu126
pip install triton matplotlib pandas
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
```

### Quick start

Check correctness (forward + backward):
```bash
python flash_attention_annotated.py
```
Run benchmark:
```bash
python benchmark.py
```

### Benchmark
Tested on 1x RTX 4090 with 24GB VRAM, 20.5 vCPU, 32GB Disk, Python 3.12.13, torch 2.9.1+cu126, flash_attn 2.8.3

Columns (latency in ms, lower is better):

- **PyTorch [FP16]** — naive eager attention, as baseline (`OOM`s in the backward pass at `SEQ_LEN=8192`).
- **Triton [FP16]** — **this repo's Triton implementation of FlashAttention-2** (`flash_attention_annotated.py`).
- **Flash-2** — official [`flash-attn`](https://github.com/Dao-AILab/flash-attention) package, as a reference.
#### BATCH_SIZE=2, NUM_HEADS=8, HEAD_DIM=64, Causal=True
##### Forward

| SEQ_LEN | PyTorch [FP16] | Triton [FP16] | Flash-2 |
|--------:|---------------:|--------------:|--------:|
|    1024 |       0.494264 |      0.037185 | 0.047281 |
|    2048 |       2.452856 |      0.094594 | 0.138736 |
|    4096 |       9.661248 |      0.290614 | 0.350165 |
|    8192 |      39.562752 |      1.005270 | 1.111300 |

![fused-attention-batch2-head8-d64-fwd-causal=True](fused-attention-batch2-head8-d64-fwd-causal=True.png)

##### Backward

| SEQ_LEN | PyTorch [FP16] | Triton [FP16] | Flash-2 |
|--------:|---------------:|--------------:|--------:|
|    1024 |       0.878206 |      0.151420 | 0.232541 |
|    2048 |       4.199185 |      0.369201 | 0.291051 |
|    4096 |      16.513869 |      1.088047 | 0.825536 |
|    8192 |            OOM |      3.673668 | 2.736557 |

![fused-attention-batch2-head8-d64-bwd-causal=True](fused-attention-batch2-head8-d64-bwd-causal=True.png)

#### BATCH_SIZE=2, NUM_HEADS=8, HEAD_DIM=64, Causal=False
##### Forward

| SEQ_LEN | PyTorch [FP16] | Triton [FP16] | Flash-2 |
|--------:|---------------:|--------------:|--------:|
|    1024 |       0.471079 |      0.037021 | 0.045382 |
|    2048 |       2.116416 |      0.119964 | 0.132848 |
|    4096 |       8.266924 |      0.443634 | 0.466658 |
|    8192 |      33.010303 |      1.726461 | 1.796358 |

![fused-attention-batch2-head8-d64-fwd-causal=False](fused-attention-batch2-head8-d64-fwd-causal=False.png)

##### Backward

| SEQ_LEN | PyTorch [FP16] | Triton [FP16] | Flash-2 |
|--------:|---------------:|--------------:|--------:|
|    1024 |       0.829723 |      0.196523 | 0.240938 |
|    2048 |       3.621997 |      0.471032 | 0.341893 |
|    4096 |      14.175968 |      1.683400 | 1.220950 |
|    8192 |            OOM |      6.406176 | 4.682674 |

![fused-attention-batch2-head8-d64-bwd-causal=False](fused-attention-batch2-head8-d64-bwd-causal=False.png)
