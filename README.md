# blood-npu

A from-scratch, multi-model LLM inference engine written in the [Blood](https://github.com/anomalyco/blood) programming language for **Snapdragon X Elite** (Windows 11 ARM64) — **zero QNN DLL, zero DirectML, zero `llama.cpp`, zero C host code**.

Every byte of host memory, thread scheduling, SPIR-V shader assembly, and accelerator dispatch is owned directly in Blood:
- **Oryon 12-core CPU (`BLOOD_CPU=oryon-1`)** — ARMv8.2 NEON `std.simd.i8x16.sdot` + `f32x4` SIMD kernels with zero per-token heap allocations.
- **Qualcomm Adreno X1-85 GPU** — 100% pure-Blood Vulkan 1.4 loader (`@indirect` calls to `vulkan-1.dll`) with a pure-Blood SPIR-V compute shader assembler (no Vulkan SDK, no `glslang`/`dxc`) and verified zero-copy `VK_EXT_external_memory_host` over `VirtualAlloc` and NPU `rpcmem` pages.
- **Hexagon v73 NPU (HTP0)** — 100% pure-Blood FastRPC / RPCMEM / DSPQueue transport (`@indirect` calls to OS `libcdsprpc.dll`) driving our own clean-room 4×-HVX + DDR→VTCM User DMA Hexagon v73 DSP skel (`libblood_htp_v73.so`).

---

## Verified Live End-to-End Inference (Snapdragon X Elite X1E80100, 32 GB LPDDR5X-8448)

### 1. `LoyalAI/Loyal-Puli-1.5-30B` (27.85B ternary, 52 layers, `puli/`)
- **Correctness:** 52-layer logits match an independent NumPy f64 forward pass within `0.03` on CPU and `0.003` on GPU (`"The capital of France is"` → `" Paris"` `18.0668` GPU f32 / `18.0684` GPU FP16 / `18.05` CPU vs `18.07` f64 ref); tokenizer matches HuggingFace `tokenizers` on `1,514/1,514` texts; 2,432-token long-context recall verified past the 2,048 sliding window.
- **Live 128-token generation (`"Why does ice float? Answer concisely."`, 161-token prefill):**

| Backend | Prefill | Decode | Peak Resident RAM | Notes |
|---|---:|---:|---:|---|
| **CPU (12t Oryon `SDOT`)** | **17.0 tok/s** | **6.35 tok/s** sustained (8.8 cool) | **8.03 GB** (7.75 cool) | Zero heap allocs in forward |
| **Hybrid (CPU prefill + Adreno GPU FP16)** | **16.0 tok/s** | **3.85 tok/s** | **8.70 GB** | Token-for-token identical to f32; bottlenecked by 209 Vulkan submits/tok (6.4s fence wait + 6.6s staging — fusing per-layer norms/attn in SPIR-V unlocks ~9–10 tok/s) |
| **Hybrid (CPU prefill + Adreno GPU f32)** | **15.5 tok/s** | **2.92 tok/s** | **8.93 GB** | Exact f32 (`5.9 ppm` vs f64) |

- **Full 128K KV cache (`--ctx 131072`), per-head `Q8` KV quantization (`--kv-quant q8`), and persistent prefix reuse (`--chat` / `--prefix-bench`):**
  - 39 of 52 layers stay capped at `sliding_window = 2048` (`81.8 MB` f16 / `42.2 MB` q8); only the 13 global layers scale to `131,072` tokens (`1,744.8 MB` f16 → `899.7 MB` q8).
  - Single-step global attention at 131,072 positions: `5.9 ms/layer` (`f16`) → **`4.2 ms/layer` (`q8`)**, 0 heap allocations in `forward`.

| 128K KV Benchmark (Live 30B, `--ctx 131072`) | Metric | Result | Notes |
|---|---|---:|---|
| CPU `--kv-quant f16` | KV cache / Peak RAM | **1,826.6 MB** / **9,569.3 MB** | `' Paris'` logit `18.0639` |
| CPU `--kv-quant q8` | KV cache / Peak RAM | **941.9 MB** / **8,684.8 MB** | `' Paris'` logit `18.0600` (Δ `0.004`), 48% less KV RAM |
| `--prefix-bench` (680-token prefix, `q8`) | Turn-1 → Turn-2 TTFT | **57.34 s → 2.272 s** | **25.2× faster** TTFT, secret recalled (`PASS`) |
| `--prefix-bench --prefix-tokens 2300` (2,473-token prefix, `q8`) | Turn-1 → Turn-2 TTFT | **207.08 s → 2.092 s** | **99.0× faster** TTFT, secret recalled past 2,048 window (`PASS`) |

### 2. `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`Q8_0` GGUF, 4.39 GB, looped GDP, `dory2/`)
- **Architecture:** 14 input layers + 24 shared Gated DeltaProduct (`householder=3`) / attention / `relu2` layers looped `k = 1..4` times + 14 output layers. All 774 GGUF tensors loaded via zero-copy `MapViewOfFile`, **0 heap allocations** in forward passes.
- **Live 64-token generation (12t Oryon `SDOT`):**

| Loop Count | Prefill | Decode | Peak RAM |
|---|---:|---:|---:|
| **`--loops 1`** (fast) | **73–90 tok/s** | **20.6–21.2 tok/s** | **4.46 GB** |
| **`--loops 4`** (124 effective layers) | **29–35 tok/s** | **8.9–9.5 tok/s** | **4.51 GB** |

---

## 3-Engine Parallel CPU + GPU + NPU Co-Execution (`tri_compute/`)

All three compute engines (**12-core Oryon CPU `SDOT` + Adreno X1-85 Vulkan SPIR-V GPU + Hexagon v73 4× HVX NPU**) execute **simultaneously** on **one shared zero-copy 76.6 MB `rpcmem` buffer** (`VK_EXT_external_memory_host` + `fastrpc_mmap`, 128-byte-aligned disjoint output row slices in `y` for cache coherency).

Workload: Puli `gate_proj + up_proj` (`39,936 × 6,656`, `72.8 MB` packed 2-bit ternary weights, cold L2, median of 35 interleaved runs; 0 NaN, exact slice-boundary match vs `f64`):

| Mode (CPU / GPU / NPU split %) | Decode (`batch=1`) | Prefill (`batch=8`) | Prefill (`batch=16`) |
|---|---:|---:|---:|
| **A: CPU only** (12t Oryon `SDOT`) | 1.020 ms (`71.4 GB/s`, 521 GFLOP/s) | 7.163 ms (594 GFLOP/s) | 14.947 ms (569 GFLOP/s) |
| **B: GPU only** (Adreno X1-85 FP16) | 1.257 ms (`58.0 GB/s`, 423 GFLOP/s) | 7.754 ms (548 GFLOP/s) | 15.640 ms (544 GFLOP/s) |
| **C: NPU only** (Hexagon v73 4× HVX) | 1.894 ms (`38.5 GB/s`, 281 GFLOP/s) | 14.145 ms (301 GFLOP/s) | 28.160 ms (302 GFLOP/s) |
| **D: GPU + NPU** (0% CPU compute) | 0.969 ms (`75.2 GB/s`, 549 GFLOP/s, `0/57/43`) | 5.984 ms (711 GFLOP/s, `0/60/40`) | 11.866 ms (717 GFLOP/s, `0/61/39`) |
| **E: CPU + GPU + NPU (All 3)** | **0.809 ms** (best `0.744 ms`, **`90.1 GB/s`**, **657 GFLOP/s**, **1.26×**) | **3.721 ms** (best `3.417 ms`, **1,143 GFLOP/s**, **1.93×**) | **7.550 ms** (best `6.718 ms`, **1,127 GFLOP/s**, **1.98×**) |

---

## Verified Live Hardware Microbenchmarks (All 3 Engines)

| Backend | Workload | Measured Speed | Effective Bandwidth | Notes |
|---|---|---:|---:|---|
| Physical Ceiling (`bench_cold/`) | Raw `f32x4` read, 160 MiB cold (L2 flushed) | 1.57 ms | **106.9 GB/s** | 79% of 135 GB/s theoretical LPDDR5X |
| **Oryon CPU 12t** (`bench_cold/`) | `Q4_0` GEMV (`SDOT`), 160 MiB cold | 1.68 ms | **100.2 GB/s** | **93.8%** of cold DDR ceiling, 356 GFLOPS |
| **Oryon CPU 12t** (`bench_cold/`) | `Q8_0` GEMV (`SDOT`), 160 MiB cold | 1.72 ms | **97.5 GB/s** | **91.3%** of cold DDR ceiling, 184 GFLOPS |
| **Oryon CPU 12t** (`core_engine/`) | `F32` MatMul (`1024×1024×1024`) | 2.61 ms | — | **824.4 GFLOPS** pure Blood |
| **Adreno X1-85 GPU** (`puli_gpu/`) | 4-bit `lm_head` (`202048×6656`, 7 chunks) | 7.2 ms | **99.6 GB/s** | Pure-Blood SPIR-V, `max_err = 1.3e-6` |
| **Adreno X1-85 GPU** (`gpu_backend/`) | `Q8_0` GEMV (`2048×4096`, 8.91 MB) | 100 µs | **89.1 GB/s** | Zero-copy `VirtualAlloc`/`rpcmem` verified |
| **Adreno X1-85 GPU** (`puli_gpu/`) | Puli Ternary `down_proj` (`6656×19968`) | 420 µs (FP16) / 517 µs (f32) | **86.5 / 70.3 GB/s** | Verified on real `layer-00.st` weights |
| **Hexagon v73 NPU** (`dsp/`) | `Q8_0` GEMV (`2048×4096`, 4× HVX + VTCM DMA) | 159 µs | **61 GB/s** | **9.4× faster** than 1-thread v0 (`1489 µs`) |
| **Hexagon v73 NPU** (`dsp/`) | `Q4_0` GEMV (`2048×4096`, 4× HVX + VTCM DMA) | 139 µs | **33.9 GB/s** | 300/300 checks passing on live NPU |
| **Hexagon v73 NPU** (`dsp/`) | Puli Ternary `gate_proj` (`19968×6656`, 4× HVX asm) | 870 µs | **41.9 GB/s** | 3.25 ms / layer via `exec_batch` (`5.75–5.92 tok/s` upper bound) |

---

## Repository Layout

| Package | Purpose |
|---|---|
| [`puli/`](puli/) | 100% pure-Blood 52-layer `Loyal-Puli-1.5-30B` runner (safetensors mmap, ternary codec, BPE tokenizer, 128K `f16`/`q8` KV cache, persistent prefix reuse `--chat`/`--prefix-bench`, CPU + Adreno Vulkan GPU backends) |
| [`tri_compute/`](tri_compute/) | Pure-Blood 3-engine parallel **CPU + GPU + NPU** co-execution engine & benchmark over one zero-copy `rpcmem` buffer (`1.14 TFLOP/s` prefill, `1.26×–1.98×` over fastest single engine) |
| [`dory2/`](dory2/) | 100% pure-Blood `NVIDIA-Nemotron-Labs-Dory2.0-4B` runner (zero-copy GGUF mmap, Gated DeltaProduct `householder=3`, `relu2`, elastic `k=1..4` loops) |
| [`core_engine/`](core_engine/) | Pure-Blood GGUF v2/v3 parser, `Q8_0`/`Q4_0` NEON `SDOT` kernels, `ComputeBackend` service, KV-cached Llama/Qwen transformer |
| [`gpu_backend/`](gpu_backend/) | Pure-Blood Vulkan 1.4 compute runtime + SPIR-V shader builder + zero-copy `VK_EXT_external_memory_host` for Adreno X1-85 |
| [`puli_gpu/`](puli_gpu/) | Pure-Blood Adreno X1-85 SPIR-V ternary (`glimmer-ternary-v1`) + 512-pt FWHT + 4-bit `lm_head` kernel benchmarks |
| [`npu_transport/`](npu_transport/) | Pure-Blood Win32 `VirtualAlloc`/`MapViewOfFile`/affinity + FastRPC/RPCMEM/DSPQueue transport & `blood_htp` client |
| [`dsp/`](dsp/) | Clean-room Hexagon v73 DSP6 skel (`libblood_htp_v73.so`, 4× HVX + HAP turbo + DDR→VTCM User DMA + Puli ternary asm) & `ABI.md` |
| [`bench_cold/`](bench_cold/) | 160 MiB L2-flushed cold-LPDDR5X memory bandwidth & `SDOT` GEMV benchmark |

---

## Building (Native Windows ARM64, No WSL)

Requires Blood `0.0.22+`, LLVM/Clang `22+` (`clang.exe`, `lld-link.exe`), and VS2022 ARM64 BuildTools:

```powershell
$env:Path = "$env:LOCALAPPDATA\Programs\Blood\bin;C:\Program Files\LLVM\bin;$env:Path"
$env:BLOOD_CPU = "oryon-1"

# Run Loyal-Puli-1.5-30B with full 128K Q8 KV cache & prefix reuse
cd puli
blood build --target windows-arm64 --release -o puli.exe
.\puli.exe --model ..\..\models\Loyal-Puli-1.5-30B --backend cpu --ctx 131072 --kv-quant q8 --prefix-bench

# Run 3-engine parallel CPU + GPU + NPU co-execution benchmark
cd ..\tri_compute
blood build --target windows-arm64 --release -o tri_compute.exe
$env:ADSP_LIBRARY_PATH = (Resolve-Path ..\dsp\build).Path
.\tri_compute.exe

# Run Dory2.0-4B (elastic k=1..4 loops)
cd ..\dory2
blood build --target windows-arm64 --release -o dory2.exe
.\dory2.exe --model ..\..\models\Dory2.0-4B\Dory2.0-4B-Q8_0.gguf --loops 4 --prompt "Why does ice float?" --max-tokens 128
```

*(Note: unset `BLOOD_CPU` when running `blood test`, since Blood's test runner executes on x86-64 on Windows.)*

## License

No Anthropic License v1.0 (NAL) — see [`LICENSE`](LICENSE).
