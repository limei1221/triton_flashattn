import torch
import triton

from flash_attention_annotated import attention

DEVICE = "cuda"


try:
    from flash_attn.flash_attn_interface import \
        flash_attn_qkvpacked_func as flash_attn_func
    HAS_FLASH = True
except BaseException:
    HAS_FLASH = False

BATCH_SIZE, NUM_HEADS, HEAD_DIM = 2, 8, 64
# vary seq length for fixed head and batch=4
configs = []
for mode in ["fwd", "bwd"]:
    for causal in [True, False]:
        configs.append(
            triton.testing.Benchmark(
                x_names=["SEQ_LEN"],
                x_vals=[2**i for i in range(10, 14)],
                line_arg="provider",
                line_vals=["pytorch-fp16", "triton-fp16"] + (["flash"] if HAS_FLASH else []),
                line_names=["PyTorch [FP16]", "Triton [FP16]"] + (["Flash-2"] if HAS_FLASH else []),
                styles=[("red", "-"), ("blue", "-"), ("green", "-")],
                ylabel="ms",
                plot_name=
                f"fused-attention-batch{BATCH_SIZE}-head{NUM_HEADS}-d{HEAD_DIM}-{mode}-causal={causal}",
                args={
                    "NUM_HEADS": NUM_HEADS,
                    "BATCH_SIZE": BATCH_SIZE,
                    "HEAD_DIM": HEAD_DIM,
                    "mode": mode,
                    "causal": causal,
                },
            ))


def PytorchAttention(Q, K, V, causal, sm_scale, dtype=torch.float16):
    S = torch.matmul(Q, K.transpose(2, 3)) * sm_scale
    if causal:
        MASK = torch.tril(torch.ones((Q.shape[2], K.shape[2]), device=Q.device))
        S[:, :, MASK == 0] = float("-inf")
    P = torch.softmax(S.float(), dim=-1).half()
    O = torch.matmul(P, V).to(dtype)
    return O


@triton.testing.perf_report(configs)
def bench_flash_attention(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM, causal, mode, provider, device=DEVICE):
    assert mode in ["fwd", "bwd"]
    dtype = torch.float16
    if "pytorch" in provider:
        # Eager backward keeps the full O(SEQ_LEN^2) graph alive (retain_graph=True), which OOMs
        # at long sequences; skip it past 4096. Forward fits, so it still sweeps to 8192.
        if mode == "bwd" and SEQ_LEN > 4096:
            return float("nan")
        q = torch.randn((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        k = torch.randn((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        v = torch.randn((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        sm_scale =  1 / (HEAD_DIM**0.5)
        fn = lambda: PytorchAttention(q, k, v, causal, sm_scale)
        if mode == "bwd":
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: o.backward(do, retain_graph=True)
        ms = triton.testing.do_bench(fn)

    if "triton" in provider:
        q = torch.randn((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        k = torch.randn((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        v = torch.randn((BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        sm_scale =  1 / (HEAD_DIM**0.5)
        fn = lambda: attention(q, k, v, causal, sm_scale)
        if mode == "bwd":
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: o.backward(do, retain_graph=True)
        ms = triton.testing.do_bench(fn)

    if provider == "flash":
        qkv = torch.randn((BATCH_SIZE, SEQ_LEN, 3, NUM_HEADS, HEAD_DIM), dtype=dtype, device=device, requires_grad=True)
        fn = lambda: flash_attn_func(qkv, causal=causal)
        if mode == "bwd":
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: o.backward(do, retain_graph=True)
        ms = triton.testing.do_bench(fn)
    # flops_per_matmul = 2.0 * BATCH_SIZE * NUM_HEADS * SEQ_LEN * SEQ_LEN * HEAD_DIM
    # total_flops = 2 * flops_per_matmul
    # if causal:
    #     total_flops *= 0.5
    # if mode == "bwd":
    #     total_flops *= 2.5  # 2.0(bwd) + 0.5(recompute)
    # return total_flops * 1e-12 / (ms * 1e-3)
    return ms


if __name__ == "__main__":
    bench_flash_attention.run(save_path=".", print_data=True)
