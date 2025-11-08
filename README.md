## Triton implementation of FlashAttention-2

### Setup
```bash
pip install triton matplotlip pandas flash-attn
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
