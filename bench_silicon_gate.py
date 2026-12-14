import argparse
import logging
import time
from phonon.run_safety import ActiveClock, ThermalGuard, temperature
import torch

def bench_gemm(name: str, fn, flops: int, warmup: int = 10, iters: int = 100):
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    print(f"{name:22s}: {flops / (dt * 1e12):6.2f} TFLOPS ({dt * 1e3:6.3f} ms/iter)")

    return flops / (dt * 1e12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--managed", action="store_true",
                        help="Test training cooldowns separately from unrestricted sustained load")
    args = parser.parse_args()
    rates = {}
    assert torch.cuda.is_available(), "CUDA GPU not detected."
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | SMs: {props.multi_processor_count} | CC: {props.major}.{props.minor}")

    torch.set_float32_matmul_precision("high")
    M = K = N = 4096
    flops = 2 * M * K * N

    for name, dtype in [("BF16 (FP32-acc)", torch.bfloat16), ("FP16 (default acc)", torch.float16)]:
        a = torch.randn(M, K, device="cuda", dtype=dtype)
        b = torch.randn(K, N, device="cuda", dtype=dtype)
        rates[dtype] = bench_gemm(name, lambda: a @ b, flops)

    # Probe AD107 sm_89 native FP8 Tensor Cores (torch._scaled_mm)
    try:
        a_f8 = torch.randn(M, K, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        b_f8 = torch.randn(N, K, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
        s_a = torch.ones(1, device="cuda", dtype=torch.float32)
        s_b = torch.ones(1, device="cuda", dtype=torch.float32)
        rates["fp8"] = bench_gemm("FP8 E4M3 (_scaled_mm)", lambda: torch._scaled_mm(a_f8, b_f8, scale_a=s_a, scale_b=s_b, out_dtype=torch.bfloat16), flops)
    except Exception as e:
        print(f"FP8 probe skipped: {e}")

    # Effective GDDR6 ECC copy bandwidth
    x = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    y = torch.empty_like(x)
    for _ in range(5):
        y.copy_(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        y.copy_(x)
    torch.cuda.synchronize()
    bw = (50 * 2 * x.numel()) / ((time.perf_counter() - t0) * 1e9)
    print(f"Device copy bandwidth   : {bw:6.1f} GB/s")

    clock = ActiveClock()
    guard = ThermalGuard(high=78, low=65)
    start = time.monotonic()
    peak = None
    while clock.elapsed < args.seconds:
        for _ in range(64):
            _ = a @ b
        torch.cuda.synchronize()
        temp = temperature()
        if temp is None:
            raise SystemExit("Thermal gate unavailable: no GPU temperature reading")
        peak = max(peak or 0, temp)
        if peak >= 82:
            raise SystemExit(f"Thermal gate failed at {peak} C")
        if args.managed:
            guard.check(clock, logging.getLogger(__name__), torch.cuda.synchronize)
            if guard.peak and guard.peak >= 82:
                raise SystemExit(f"Thermal gate failed at {guard.peak} C")
    if args.managed:
        print(f"Managed test, cooldown seconds: {time.monotonic() - start - clock.elapsed:.1f}")
        peak = max(peak or 0, guard.peak or 0)
    print("Peak temperature (C)", peak if peak else "unverified")
    if rates.get("fp8", 0) > 2 * rates[torch.bfloat16]:
        print("Benchmark --enable-fp8 against BF16 on real training steps.")
    else:
        print("Use default BF16.")


if __name__ == "__main__":
    main()
