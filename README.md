## Triton implementation of FlashAttention-2

### Setup
```bash
pip install triton matplotlib pandas flash-attn
```

### Quick start

Check correctness (forward + backward):
```bash
python triton_swiglu_fused.py
```
Run benchmark:
```bash
python benchmark.py
```

### Benchmark
#### BATCH_SIZE=2, NUM_HEADS=8, HEAD_DIM=64, Causal=True
* Forward
![fused-attention-batch2-head8-d64-fwd-causal=True](fused-attention-batch2-head8-d64-fwd-causal=True.png)

* Backward
![fused-attention-batch2-head8-d64-bwd-causal=True](fused-attention-batch2-head8-d64-bwd-causal=True.png)

#### BATCH_SIZE=2, NUM_HEADS=8, HEAD_DIM=64, Causal=False
* Forward
![fused-attention-batch2-head8-d64-fwd-causal=False](fused-attention-batch2-head8-d64-fwd-causal=False.png)

* Backward
![fused-attention-batch2-head8-d64-bwd-causal=False](fused-attention-batch2-head8-d64-bwd-causal=False.png)
