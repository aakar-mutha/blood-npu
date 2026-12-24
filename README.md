# blood-npu

A from-scratch, multi-model LLM inference engine written in the [Blood](https://github.com/anomalyco/blood) programming language for **Snapdragon X Elite** (Windows 11 ARM64) — **zero QNN DLL, zero DirectML, zero `llama.cpp`, zero C host code**.

Every byte of host memory, thread scheduling, shader assembly, and accelerator dispatch is owned directly in Blood:
- **Oryon 12-core CPU (`BLOOD_CPU=oryon-1`)** — ARMv8.2 NEON `std.simd.i8x16.sdot` + `f32x4` SIMD kernels with zero per-token heap allocations.
- **Qualcomm Adreno X1-85 GPU** — 100% pure-Blood Vulkan loader (`@indirect` calls to `vulkan-1.dll`) with a pure-Blood SPIR-V compute shader assembler (no Vulkan SDK, no `glslang`/`dxc`) and verified zero-copy `VK_EXT_external_memory_host` over `VirtualAlloc` and NPU `rpcmem` pages.
- **Hexagon v73 NPU (HTP0)** — 100% pure-Blood FastRPC / RPCMEM / DSPQueue transport (`@indirect` calls to OS `libcdsprpc.dll`) driving our own clean-room 4×-HVX + DDR→VTCM User DMA Hexagon v73 DSP skel (`libblood_htp_v73.so`).

---

## Verified Live Hardware Benchmarks (Snapdragon X Elite X1E80100, 32 GB LPDDR5X-8448)

### Cold Memory Bandwidth & Compute

| Backend | Workload | Measured Speed | Effective Bandwidth | Notes |
|---|---|---:|---:|---|
| Physical Ceiling (`bench_cold/`) | Raw `f32x4` read, 160 MiB cold (L2 flushed) | 1.57 ms | **106.9 GB/s** | 79% of 135 GB/s theoretical LPDDR5X |
| **Oryon CPU 12t** (`bench_cold/`) | `Q4_0` GEMV (`SDOT`), 160 MiB cold | 1.68 ms | **100.2 GB/s** | **93.8%** of cold DDR ceiling, 356 GFLOPS |
| **Oryon CPU 12t** (`bench_cold/`) | `Q8_0` GEMV (`SDOT`), 160 MiB cold | 1.72 ms | **97.5 GB/s** | **91.3%** of cold DDR ceiling, 184 GFLOPS |
| **Oryon CPU 12t** (`core_engine/`) | `F32` MatMul (`1024×1024×1024`) | 2.61 ms | — | **824.4 GFLOPS** pure Blood |
| **Adreno X1-85 GPU** (`puli_gpu/`) | 4-bit `lm_head` (`202048×6656`, 7 chunks) | 7.2 ms | **99.6 GB/s** | Pure-Blood SPIR-V, `max_err = 1.3e-6` |
| **Adreno X1-85 GPU** (`gpu_backend/`) | `Q8_0` GEMV (`2048×4096`, 8.91 MB) | 100 µs | **89.1 GB/s** | Zero-copy `VirtualAlloc`/`rpcmem` verified |
| **Adreno X1-85 GPU** (`puli_gpu/`) | Puli Ternary `down_proj` (`6656×19968`) | 420 µs (FP16) / 517 µs (f32) | **86.5 / 70.3 GB/s** | Verified on real `layer-00.st` weights |
| **Hexagon v73 NPU** (`dsp/`) | `Q8_0` GEMV (`2048×4096`, 4× HVX + VTCM DMA) | 160–171 µs | **52–56 GB/s** | **9× faster** than 1-thread v0 (`1489 µs`) |
| **Hexagon v73 NPU** (`dsp/`) | `Q4_0` GEMV (`2048×4096`, 4× HVX + VTCM DMA) | 139 µs | — | 300/300 checks passing on live NPU |

### Live 30B End-to-End Inference (`LoyalAI/Loyal-Puli-1.5-30B`, 27.85B params, 52 layers)
- **Peak Resident RAM:** **7.75 GB** (`7.87 GB` at 2,432-token context)
- **Correctness:** Top-5 logits match an independent 52-layer NumPy f64 forward pass within `0.03` (`"The capital of France is"` → `" Paris"` `18.05` vs `18.07`); tokenizer matches HuggingFace `tokenizers` on `1,514/1,514` texts.
- **Oryon CPU (12t, pure Blood):** **17.0 tok/s** prefill, **8.8 tok/s** decode when cool (`4.1–5.3 tok/s` when thermally throttled to 1.92 GHz).
- **Adreno X1-85 GPU (pure Blood Vulkan):** **8.2–9.6 tok/s** projected sustained decode (integration in progress).

---

## Repository Layout

| Package | Purpose |
|---|---|
| [`core_engine/`](core_engine/) | Pure-Blood zero-copy GGUF v2/v3 parser, `Q8_0`/`Q4_0` NEON `SDOT` kernels, `ComputeBackend` service, KV-cached Llama/Qwen transformer |
| [`gpu_backend/`](gpu_backend/) | Pure-Blood Vulkan 1.4 compute runtime + SPIR-V shader builder + zero-copy `VK_EXT_external_memory_host` for Adreno X1-85 |
| [`puli_gpu/`](puli_gpu/) | Pure-Blood Adreno X1-85 SPIR-V ternary (`glimmer-ternary-v1`) + 512-pt FWHT + 4-bit `lm_head` kernels |
| [`npu_transport/`](npu_transport/) | Pure-Blood Win32 `VirtualAlloc`/`MapViewOfFile`/affinity + FastRPC/RPCMEM/DSPQueue transport & `blood_htp` client |
| [`dsp/`](dsp/) | Clean-room Hexagon v73 DSP6 skel (`libblood_htp_v73.so`, 4× HVX + HAP turbo + DDR→VTCM User DMA) & `ABI.md` |
| [`puli/`](puli/) | 100% pure-Blood 52-layer `Loyal-Puli-1.5-30B` runner (safetensors mmap, ternary codec, BPE tokenizer, CPU/GPU backends) |
| [`bench_cold/`](bench_cold/) | 160 MiB L2-flushed cold-LPDDR5X memory bandwidth & `SDOT` GEMV benchmark |

---

## Building (Native Windows ARM64, No WSL)

Requires Blood `0.0.22+`, LLVM/Clang `22+` (`clang.exe`, `lld-link.exe`), and VS2022 ARM64 BuildTools:

```powershell
$env:Path = "$env:LOCALAPPDATA\Programs\Blood\bin;C:\Program Files\LLVM\bin;$env:Path"
$env:BLOOD_CPU = "oryon-1"

cd core_engine
blood build --target windows-arm64 --release -o core_engine.exe
.\core_engine.exe
```

*(Note: unset `BLOOD_CPU` when running `blood test`, since the Blood test host runs x86-64 on Windows.)*

## License

No Anthropic License v1.0 (NAL) — see [`LICENSE`](LICENSE).
