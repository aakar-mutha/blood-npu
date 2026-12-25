# blood-npu

A from-scratch, multi-model LLM inference engine & OpenAI-compatible HTTP/SSE server written in the [Blood](https://github.com/anomalyco/blood) programming language for **Snapdragon X Elite** (Windows 11 ARM64) — **zero QNN DLL, zero DirectML, zero `llama.cpp`, zero C host code**.

Every byte of host memory, thread scheduling, Winsock2 networking, SPIR-V shader assembly, and accelerator dispatch is owned directly in Blood:
- **Oryon 12-core CPU (`BLOOD_CPU=oryon-1 --lto thin`)** — ARMv8.2 NEON `std.simd.i8x16.sdot` + `f32x4` SIMD kernels hitting **97–105 GB/s** (`91–98%` of cold LPDDR5X ceiling) across `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_0`, and 2-bit ternary with **0 heap allocations** in forward passes.
- **Hexagon v73 NPU — HMX Tensor Core + 4× HVX (`dsp_hmx/`, `dsp/`)** — 100% pure-Blood FastRPC / RPCMEM transport driving our clean-room unsigned-PD Hexagon v73 skels: **46.4 TOPS peak INT8 / 11.7 TFLOP/s peak FP16** on HMX, plus native-format DDR→VTCM→HMX LLM prefill kernels (`OP_HMX_TERN_PULI` `6.2 TFLOP/s`, `OP_HMX_Q4_K` `4.5 TFLOP/s`, `OP_HMX_Q8_0` `4.1 TFLOP/s`) with **zero weight repacking**.
- **Qualcomm Adreno X1-85 GPU** — 100% pure-Blood Vulkan 1.4 loader (`@indirect` to `vulkan-1.dll`) + pure-Blood SPIR-V compute shader assembler (no Vulkan SDK / `glslang` / `dxc`) with verified zero-copy `VK_EXT_external_memory_host` over `VirtualAlloc` and NPU `rpcmem` pages.

---

## Verified Live End-to-End Inference (Snapdragon X Elite X1E80100, 32 GB LPDDR5X-8448)

### 1. `LoyalAI/Loyal-Puli-1.5-30B` (27.85B ternary, 52 layers, 128K KV, `puli/`)
- **HMX Prefill + Rolling 2.8 GB NPU Window (`--backend tri`, `12/0/88`):** Maps up to 2.8 GB / 16 `rpcmem` slabs at once across 6.02 GB of NPU-owned ternary weights (zero weight duplication); CPU reads those exact `rpcmem` rows in place during `B=1` decode.
- **Correctness:** `' Paris'` logit `18.0639` on both CPU & HMX `tri` (vs `18.07` NumPy f64 ref); tokenizer matches HuggingFace on `1,514/1,514` texts; 0 heap allocs in `forward`; 0 NPU fallbacks.

| Benchmark (Live 30B, `--ctx 131072 --kv-quant q8`) | CPU (12t Oryon) | HMX `tri` (`12/0/88`) | Speedup |
|---|---:|---:|---:|
| **680-token prefill (Turn-1 TTFT)** | 46.88 s (`14.5 tok/s`) | **8.52 s (`79.9 tok/s`)** | **5.5×** |
| **2,473-token prefill (Turn-1 TTFT, past 2K window)** | 201.2 s (`12.3 tok/s`) | **37.2 s (`66.5 tok/s`)** | **5.4×** |
| **Turn-2 cached TTFT (680 / 2,473 prefix, secret recall PASS)** | 3.62 s / 3.0 s | **0.85 s / 1.62 s** | **55× / 124×** vs cold CPU |
| **161-token prompt prefill / decode** | 17.7–19.7 / 8.8–9.3 tok/s | **66.7–69.5** / 7.3–9.2 tok/s | **3.6×** prefill |
| **128K KV cache footprint (`f16` → `q8`)** | 1,826.6 MB → **941.9 MB** | 941.9 MB (`q8`) | **-48% KV RAM** |
| **Peak Resident RAM (128K `q8`)** | **8.69 GB** | **9.91–9.94 GB** | Zero weight dup |

### 2. `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`Q8_0` GGUF, 4.39 GB, Looped GDP, `dory2/`)
- **Elastic Looped Architecture:** 14 input layers + 24 shared Gated DeltaProduct (`householder=3`) / attention / `relu2` layers looped `k = 1..4` times (up to 124 effective layers) + 14 output layers.
- **Zero-Extra-Weight Self-Speculative Loops (`--speculate`):** Drafts up to 4 tokens cheaply at `--loops 1`, verifies batched at `--loops 4` with bit-exact greedy match and clean GDP recurrent + KV state rollback (**90–94% acceptance**, **1.25×–1.45×** faster 4-loop decode).
- **HMX Prefill (`--backend tri`, `13/7/80` prefill / `60/40/0` decode, `--lto thin`):**

| Benchmark (Live Dory2.0-4B `Q8_0`) | CPU (12t Oryon) | HMX `tri` | Notes |
|---|---:|---:|---|
| **1,058-token prefill, 4 loops (`--prefix-bench`)** | 32.14 s (`33 tok/s`) | **9.49 s (`111.5 tok/s`)** | **3.4× faster**, Turn-2 cached **`0.52 s`**, recall PASS |
| **1,058-token prefill, 1 loop (`--prefix-bench`)** | ~12 s (`88 tok/s`) | **3.88–4.58 s (`231–273 tok/s`)** | **2.6–3.1× faster**, Turn-2 cached **`0.24–0.28 s`**, recall PASS |
| **4-loop decode (plain → `--speculate`, cool)** | 9.26 → **11.58 tok/s** | 7.99 → **11.60–11.95 tok/s** | **90–94% draft acceptance**, bit-exact greedy |
| **1-loop decode (cool)** | **21.15 tok/s** | 18.3 tok/s | Peak RAM **4.46–5.20 GB** |

### 3. `inclusionAI/Uni-Merge-Qwen3.5-0.8B` (Gated DeltaNet + Full Attn + MTP, 256K KV, `qwen35/`)
- **Architecture:** 18 × Gated DeltaNet linear-attention layers (`O(1)` 20.6 MB recurrent state) + 6 × full-attention layers (`8 Q / 2 KV × 256`, partial RoPE `0.25`, output gate) + 1 built-in MTP speculative head, quantized on-the-fly from BF16 → `Q8_0` in `0.6–0.8 s` (`0.88–0.92 GB` resident RAM, **0 heap allocs** in forward).
- **Exactness:** `' Paris'` logit `14.9374` (`--bf16`) vs HuggingFace PyTorch `f32` `14.9374` (exact match to 4 decimal places!), `14.9497` (`Q8_0`); 337-token top logit `19.3563` on HMX vs `19.3723` HF; greedy & sampled `--mtp` output is **byte-identical** to normal decoding.

| Benchmark (Live `Uni-Merge-Qwen3.5-0.8B`) | CPU (`Q8_0`) | HMX `tri` | Notes |
|---|---:|---:|---|
| **1,067-token prefill (`--prefix-bench`)** | 753 tok/s (`1.42 s`) | **931 tok/s (`1.15 s`)** | Turn-2 cached **`0.056 s` (56 ms!)**, recall PASS |
| **Decode — Code (`--mtp`, 93% acceptance)** | 79 → **110 tok/s** | **110 tok/s** | Byte-identical output, 0 extra model files |
| **Decode — Prose (`--mtp`, 55% acceptance)** | 80 → **91 tok/s** | **91 tok/s** | 32K needle recall verified (`PASS`) |
| **256K KV cache (`--ctx 262144`)** | 3.22 GB `f16` / **1.64 GB `q8`** | **0.92 GB** resident at 1K tok | Demand-paged on Windows |

### 4. Universal Pure-Blood GGUF Runner (`gguf_runner/`)
Supports standard Hugging Face GGUF architectures (**Llama-3, Qwen3 with QK-norm, Qwen2.5 with QKV bias, Mistral, Gemma 1–3**) and K-quants (**`Q4_K_M`, `Q6_K`, `Q5_K`, `Q8_0`, `Q4_0`**) with GGUF-embedded BPE/SentencePiece tokenization, 128K `f16`/`q8` KV cache, Adreno Vulkan SPIR-V GPU, and Hexagon HMX prefill (`OP_HMX_Q4_K` + `OP_HMX_Q8_0`):

| Real HF GGUF Model (~650-token prompt) | CPU Prefill / Decode | HMX `tri` (`0,100`) Prefill / Decode | Speedup |
|---|---:|---:|---:|
| **`Llama-3.2-1B Q4_K_M`** | 199 / 60 (peak 87) tok/s | **502 (peak 664)** / 54 (peak 77) tok/s | **2.5× prefill** |
| **`Qwen3-0.6B Q8_0`** | 280 / 80 (peak 92) tok/s | **559 (peak 721)** / 64 (peak 83) tok/s | **2.0× prefill** |
| **`TinyLlama-1.1B Q4_K_M`** | — / up to 98 tok/s | CPU `Q4_K` **100.0 GB/s** | GPU up to 71 tok/s |
| **`Gemma-3-270m Q8_0`** | — / up to 164 tok/s | CPU `Q8_0` **104.9 GB/s** | GPU up to 121 tok/s |

*(HMX FP16 prefill also cuts synthetic logit error ~2× vs CPU int8 activations: `0.82%` vs `1.70%` on Qwen3, `1.82%` vs `3.72%` on Llama-3.)*

---

## Hexagon v73 HMX Tensor Core & 3-Engine Co-Execution Benchmarks

### Clean-Room Hexagon v73 HMX (`dsp_hmx/`, Zero QNN, Unsigned PD)
- **Peak VTCM throughput (`1401–1405 MHz`):** **46.43 TOPS INT8** (`16,514 MAC/cycle`, 0 wrong of 4096) · **11.67 TFLOP/s FP16** (`4,163 MAC/cycle`, 0 NaN) · **62.6 GB/s** DDR→VTCM User DMA.
- **DDR→DDR GEMM (exact 0 wrong INT8 / 0 NaN FP16):**
  - `int8 256×4096×4096`: **0.738–0.861 ms** (**11.6 TOPS** end-to-end / **15.9 TOPS** compute, **12–14×** vs 4× HVX).
  - `fp16 256×4096×4096`: **1.227 ms** (**7.00 TFLOP/s** end-to-end / **8.48 TFLOP/s** compute, **44–52×** vs 4× HVX).
- **Native-Format Quantized LLM Prefill (`B = 128`, zero weight repacking, 163/163 checks PASS):**
  - Puli 2-bit ternary (`6656×19968`): **5.51 ms (`6.18 TFLOP/s`)** · `Q4_K` (`4096×11008`): **2.57 ms (`4.50 TFLOP/s`)** · `Q8_0` (`3072×12288`): **2.38 ms (`4.06 TFLOP/s`)**.

### 3-Engine Parallel CPU + GPU + NPU Over One Shared `rpcmem` Buffer (`tri_compute/`)
Puli `gate_proj + up_proj` (`39,936 × 6,656`, `72.8 MB` cold L2, median of 35 interleaved runs, 128-byte-aligned disjoint slices):

| Mode | Decode (`batch=1`) | Prefill (`batch=8`) | Prefill (`batch=16`) |
|---|---:|---:|---:|
| **CPU only** (12t Oryon `SDOT`) | 1.020 ms (`71.4 GB/s`, 521 GFLOP/s) | 7.163 ms (594 GFLOP/s) | 14.947 ms (569 GFLOP/s) |
| **GPU only** (Adreno X1-85 FP16) | 1.257 ms (`58.0 GB/s`, 423 GFLOP/s) | 7.754 ms (548 GFLOP/s) | 15.640 ms (544 GFLOP/s) |
| **NPU only** (Hexagon 4× HVX) | 1.894 ms (`38.5 GB/s`, 281 GFLOP/s) | 14.145 ms (301 GFLOP/s) | 28.160 ms (302 GFLOP/s) |
| **GPU + NPU** (0% CPU) | 0.969 ms (`75.2 GB/s`, 549 GFLOP/s) | 5.984 ms (711 GFLOP/s) | 11.866 ms (717 GFLOP/s) |
| **CPU + GPU + NPU (All 3)** | **0.809 ms** (best `0.744 ms`, **`90.1 GB/s`**, **1.26×**) | **3.721 ms** (**1,143 GFLOP/s**, **1.93×**) | **7.550 ms** (**1,127 GFLOP/s**, **1.98×**) |

---

## Repository Layout

| Package | Purpose |
|---|---|
| [`blood_infer/`](blood_infer/) | Unified pure-Blood multi-model CLI & Winsock2 OpenAI HTTP/1.1 + SSE server (`GET /`, `/health`, `/v1/models`, `POST /v1/chat/completions`, `/v1/completions`, `--warm` KV reuse) |
| [`web_ui/`](web_ui/) | Single-file 65 KB zero-dependency offline Chat & Live Hardware Telemetry UI served directly by `blood_infer` on `GET /` |
| [`puli/`](puli/) | 100% pure-Blood 52-layer `Loyal-Puli-1.5-30B` runner (128K `f16`/`q8` KV cache, `--chat`/`--prefix-bench`, CPU + Adreno GPU + Hexagon HMX `--backend tri`) |
| [`dory2/`](dory2/) | 100% pure-Blood `Dory2.0-4B` looped GDP runner (`--loops 1..4`, self-speculative `--speculate`, `--chat`/`--prefix-bench`, CPU + GPU + Hexagon HMX `--backend tri`) |
| [`qwen35/`](qwen35/) | 100% pure-Blood `Qwen3.5` runner (Gated DeltaNet + Partial-RoPE + output-gated attention, 256K `f16`/`q8` KV, on-the-fly `Q8_0`, Hexagon HMX `--backend tri`, built-in `--mtp` speculative decoding) |
| [`gguf_runner/`](gguf_runner/) | Universal pure-Blood GGUF runner (`Q4_K_M`, `Q6_K`, `Q5_K`, `Q8_0`, `Q4_0`, Llama-3 / Qwen3 / Qwen2.5 / Mistral / Gemma 1–3, GGUF tokenizer, CPU + GPU + Hexagon HMX `--backend tri`) |
| [`dsp_hmx/`](dsp_hmx/) | Clean-room Hexagon v73 **HMX Tensor Core** skel (`46.4 TOPS INT8`, `11.7 TFLOP/s FP16`, native Puli/`Q8_0`/`Q4_K` HMX prefill kernels) & pure-Blood `hmx_probe` |
| [`dsp/`](dsp/) | Clean-room Hexagon v73 4×-HVX + DDR→VTCM DMA skel (`libblood_htp_v73.so`) & `ABI.md` |
| [`tri_compute/`](tri_compute/) | Pure-Blood 3-engine parallel **CPU + GPU + NPU** co-execution benchmark over one zero-copy `rpcmem` buffer |
| [`npu_transport/`](npu_transport/) | Pure-Blood Win32 memory/affinity + FastRPC/RPCMEM/DSPQueue transport & `blood_htp` client |
| [`gpu_backend/`](gpu_backend/) & [`puli_gpu/`](puli_gpu/) | Pure-Blood Vulkan 1.4 compute runtime + SPIR-V assembler + Adreno X1-85 microbenchmarks |
| [`core_engine/`](core_engine/) & [`bench_cold/`](bench_cold/) | Core GGUF/transformer reference kernels & 160 MiB L2-flushed cold-LPDDR5X ceiling benchmark (`106.9 GB/s`) |

---

## Quick Start (Native Windows ARM64, No WSL)

Requires Blood `0.0.22+`, LLVM/Clang `22+`, VS2022 ARM64 BuildTools, and Hexagon SDK `6.6.0.0` (only if rebuilding the DSP `.so`):

```powershell
$env:Path = "$env:LOCALAPPDATA\Programs\Blood\bin;C:\Program Files\LLVM\bin;$env:Path"
$env:BLOOD_CPU = "oryon-1"

# Build all engines (use --lto thin for peak CPU kernel inlining)
foreach ($pkg in @("puli", "dory2", "qwen35", "gguf_runner", "blood_infer")) {
    Push-Location $pkg
    blood build --target windows-arm64 --release --lto thin -o "$pkg.exe"
    Pop-Location
}

# Launch unified OpenAI HTTP/SSE server + Web UI at http://127.0.0.1:8080/
.\blood_infer\blood_infer.exe serve --port 8080 --warm --backend tri --ctx 131072 --kv-quant q8 --loops 4 --speculate

# Or run models directly with Hexagon HMX prefill:
.\puli\puli.exe --model ..\models\Loyal-Puli-1.5-30B --backend tri --ctx 131072 --kv-quant q8 --chat
.\dory2\dory2.exe --model ..\models\Dory2.0-4B\Dory2.0-4B-Q8_0.gguf --backend tri --loops 4 --speculate --chat
.\qwen35\qwen35.exe --model ..\models\Uni-Merge-Qwen3.5-0.8B --backend tri --mtp --chat
.\gguf_runner\gguf_runner.exe --model path\to\model.gguf --backend tri --chat
```

*(Unset `BLOOD_CPU` when running `blood test`, since Blood's Windows test runner executes on x86-64.)*

## License

No Anthropic License v1.0 (NAL) — see [`LICENSE`](LICENSE).
