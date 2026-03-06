import torch
import time

def duel_benchmark_v2():
    if not torch.cuda.is_available():
        print("Error: No GPUs  found.！")
        return

    # --- Smart Environment Detection ---
    gpu_name = torch.cuda.get_device_name(0)
    # Check which backend PyTorch is compiled for.
    is_rocm = False
    if hasattr(torch, 'version') and hasattr(torch.version, 'hip') and torch.version.hip is not None:
        is_rocm = True
    
    backend_type = "ROCm Native" if is_rocm else "ZLUDA / CUDA Emulation"
    
    print(f"Detected environment: [{backend_type}]")
    print(f"Equipment Name: {gpu_name}")
    print(f"PyTorch Version: {torch.__version__}")
    print("-" * 50)

    # Test settings
    n = 8192  # Matrix size
    iters = 30 # Number of iterations

    # FP16 + FP32
    for dtype, label in [(torch.float16, "FP16 (Half Precision)"), (torch.float32, "FP32 (Single Precision)")]:
        try:
            # build data
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            b = torch.randn(n, n, device="cuda", dtype=dtype)

            # (Warm-up)
            torch.matmul(a, b)
            torch.cuda.synchronize()

            # TEST
            start_time = time.time()
            for _ in range(iters):
                torch.matmul(a, b)
            torch.cuda.synchronize()
            
            avg_time = (time.time() - start_time) / iters
            # TFLOPS : (2 * n^3) / time / 10^12
            tflops = (2.0 * n**3) / (avg_time * 1e12)

            print(f"{label:12s} | Average time: {avg_time*1000:7.2f}ms | computing power: {tflops:6.2f} TFLOPS")
            
            # clear
            del a, b
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"{label} Test failed: {e}")

    print("-" * 50)
    print("Test completed！")

if __name__ == "__main__":
    duel_benchmark_v2()
