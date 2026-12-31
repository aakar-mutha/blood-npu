# HMX matrix multiply on the Snapdragon X Elite NPU

`blood_hmx_skel.c` is a DSP module that multiplies matrices on the HMX unit of the Hexagon v73 compute DSP,
from an unsigned process on Windows. `hmx_probe.exe` is a pure-Blood host that checks it against `f64` and
times it against an HVX-only kernel. Both use Hexagon SDK 6.6.0.0 and our own code only.

    .\build-hmx.ps1                                              # DSP module: build, catalog, sign, verify
    $env:BLOOD_CPU = "oryon-1"; blood build --target windows-arm64 --release -o hmx_probe.exe
    .\hmx_probe.exe [--quick] [--runs N] [--shape int8|fp16 M K N] [--llm-prefill]

## Results

X1E80100, core clock 1401 MHz. Medians of 15 runs; T/s counts two operations per multiply-accumulate.

Tiles resident in VTCM, multiply instructions only. The accumulators are checked after every loop.

| | loop | rate | MAC per cycle |
|---|---|---|---|
| int8 x int8 | 1.5 ms | 46.0 TOPS | 16,400 |
| int8 x int8 | 7 ms / 32 ms | 27-40 / 23-35 TOPS | varies between runs |
| fp16 x fp16 | 1.5 ms | 11.5 TFLOP/s | 4,104 |
| fp16 x fp16 | 3-4 ms | 9.5-11.5 TFLOP/s | varies between runs |

HMX slows down when it stays busy for several milliseconds, while the reported clock does not change. The cause
is not known; a power limit would fit.

DDR to VTCM by user DMA: 57 GB/s with one engine, 62.6 GB/s with two or more.

From DDR to DDR, W already packed. "Call" is all DSP time (cache maintenance, locks, compute); FastRPC adds
0.1 to 0.3 ms. The HVX kernel uses 4 threads, the same weights and the same DMA.

| M x K x N | int8 HVX | int8 HMX | | fp16 HVX | fp16 HMX | |
|---|---|---|---|---|---|---|
| 32 x 256 x 256 | 29 us | 23 us, 0.18 T/s | 1.3x | 82 us | 26 us, 0.16 T/s | 3.2x |
| 64 x 1024 x 1024 | 200 us | 58 us, 2.31 T/s | 3.4x | 1048 us | 78 us, 1.72 T/s | 13x |
| 16 x 4096 x 4096 | 687 us | 299 us, 1.80 T/s | 2.3x | 4029 us | 570 us, 0.94 T/s | 7.1x |
| 32 x 4096 x 4096 | 1350 us | 310 us, 3.46 T/s | 4.4x | 8032 us | 588 us, 1.83 T/s | 14x |
| 64 x 4096 x 4096 | 2686 us | 383 us, 5.61 T/s | 7.0x | 16.0 ms | 673 us, 3.19 T/s | 24x |
| 128 x 4096 x 4096 | 5292 us | 444 us, 9.67 T/s | 12x | 31.9 ms | 757 us, 5.67 T/s | 42x |
| 256 x 4096 x 4096 | 10.5 ms | 738 us, 11.6 T/s | 14x | 63.6 ms | 1227 us, 7.00 T/s | 52x |
| 32 x 6656 x 2048 | 1107 us | 256 us, 3.41 T/s | 4.3x | 6570 us | 490 us, 1.78 T/s | 13x |
| 32 x 6656 x 4096 | 2164 us | 485 us, 3.60 T/s | 4.5x | | | |
| 128 x 6656 x 4096 | 8443 us | 634 us, 11.0 T/s | 13x | | | |

Up to about M = 64 the time is that of reading W from DDR, so a larger batch is almost free.

Accuracy: int8 is exact for every shape. fp16 has no NaN; its rms error is 2.1e-4 of the rms result and its
largest error 1.6e-2, which is half a unit in the last place of the largest results: HMX rounds each result to
fp16. With `RESIDUAL` the rms error is 2.6e-5 at no measurable cost up to M = 128 (11% at M = 256). The HVX
fp16 kernel sums in 32 bits: 1e-6.

## Weights as model files hold them

Ops 6 to 8 compute Y[B, N] = X[B, K] * W^T from the bytes of a model file: nothing is repacked, and the host needs no
second copy of W. `hmx_probe --llm-prefill` checks them against `f64` decoded from the same bytes and times them.

DSP time of a call in us, medians of 15 runs. FastRPC adds 0.1 to 0.45 ms. T/s counts two operations per weight and
token, also for weights that are zero.

| format | K x N | B = 16 | B = 32 | B = 64 | B = 128 | T/s at 128 |
|---|---|---|---|---|---|---|
| Puli | 6656 x 4096 | 816 | 875 | 1083 | 1392 | 5.01 |
| Puli | 4096 x 6656 | 879 | 952 | 1136 | 1444 | 4.83 |
| Puli | 6656 x 19968 | 3641 | 3763 | 4457 | 5507 | 6.18 |
| Puli | 19968 x 6656 | 3342 | 3397 | 4285 | 5830 | 5.84 |
| Q8_0 | 2048 x 2048 | 209 | 230 | 313 | 406 | 2.64 |
| Q8_0 | 2048 x 6144 | 560 | 633 | 710 | 908 | 3.55 |
| Q8_0 | 4096 x 4096 | 739 | 825 | 963 | 1148 | 3.74 |
| Q8_0 | 3072 x 12288 | 1637 | 1731 | 1990 | 2383 | 4.06 |
| Q8_0 | 12288 x 3072 | 1683 | 1750 | 2074 | 2519 | 3.84 |
| Q4_K | 4096 x 4096 | 674 | 761 | 883 | 1075 | 4.00 |
| Q4_K | 4096 x 11008 | 1764 | 1850 | 2150 | 2566 | 4.50 |
| Q4_K | 11008 x 4096 | 1704 | 1791 | 2173 | 2655 | 4.35 |

Rms error, relative to the root of the sum of squared terms: Puli 4.9e-4, Q8_0 3.6e-4, Q4_K 5.1e-4. The worst token in
the 163 checks has 1.5e-3, in a matrix with a single output; 6.2e-4 in the matrices above. No NaN. The checks cover B = 1, 5, 7, 16,
32, 64, 128 and 256, N that are not multiples of 64, and a batch that needs two passes. They use random weights and inputs.

Prefill speed **if these matrices were all the work**: the sum of the host round trips of one call per matrix. Norms,
attention, Puli's rotations, Dory2's small matrices and logits are not in it, so a real prefill will be slower.

| tok/s | CPU, whole model | B = 5 | B = 16 | B = 32 | B = 64 | B = 128 |
|---|---|---|---|---|---|---|
| Loyal-Puli-1.5-30B | 17 | | 20 | 38 | 64 | 102 |
| Dory2.0-4B Q8_0, 1 loop | 73-90 | 31 | 97 | 174 | 289 | 480 |
| Dory2.0-4B Q8_0, 4 loops | 29-35 | 13 | 41 | 73 | 122 | 202 |
| Llama 7B Q4_K | not measured | | 55 | 99 | 170 | 282 |

Up to B = 32 a call takes about as long as unpacking W, so small batches gain nothing: at B = 5 Dory2 is slower than on the CPU.

### Why fp16 tiles

Scales change every 128 inputs (Puli) or 32 (Q8_0, Q4_K). HMX with int8 weights would have to read out its accumulators
that often, and HVX to scale and add them. Measured for 64 tokens x 64 outputs:

| | HMX cycles |
|---|---|
| int8, multiply 128 inputs | 32 |
| int8, one readout of the accumulators | about 220 |
| fp16, multiply 128 inputs (scales are in the weights) | 128 |

So int8 takes about twice as long as fp16 on HMX alone with a readout per 128 inputs, and about 7 times as long with one per 32.
Int8 inputs would also cost accuracy.

HVX unpacking is the bottleneck up to B = 64. It is limited by the latency of each thread's instructions: one to four
threads take nearly the same time per vector. `puli_words()` is in assembly because the compiler does not pipeline
such loops; that took the Puli unpacker from 11.8 to 7.9 cycles per vector. For Q8_0 and Q4_K the 32 x 32 transpose is now a large
part. Using W as the activations and X as the weights of HMX would avoid it, but has not been tried.

## What we learned about HMX on this machine

* The compute resource manager (`HAP_compute_res_*`) gives VTCM and HMX to an unsigned process. `qurt_hmx_*`
  is not exported to it: a module that links them fails to open with 0x80000406.
* Fully releasing VTCM takes 107 us for 4 MB and 206 us for 8 MB. A cacheable reservation makes that 3 to 20 us,
  unless another session wants the memory.
* Qualcomm's V81 HMX manual covers fp16 only, and v73 differs: `cvt.hf` needs a bit that the manual calls
  reserved, or negative results become 0, and the bias load ignores its set index. The int8 instructions are not
  documented there. Their layouts, at the top of `blood_hmx_skel.c`, were measured and may not hold on other chips.
* `vdmpy sf += hf * hf` gave wrong results in the HVX kernel, so that uses qf32.
* Scalar loads from VTCM are very slow. The HVX kernels keep A in cached memory instead; before that, int8 was 11
  times slower at 64 x 1024 x 1024.
* **A hang resets the NPU.** An early version hung in three runs, always in fp16 32 x 6656 x 2048 on HMX. Windows
  then reset the NPU (LiveKernelEvent 141, `qcnspmcdm8380.sys`) and calls failed with 0x8000040d. The cause was not
  found, and restoring the old waits under a watchdog did not bring the hang back. Now every wait inside a job has
  a deadline of 300 ms and the call reports where it stopped. HVX is taken before VTCM and never waited for without
  a limit while VTCM is held. Since then it has not happened, in more than 30,000 calls, 16,800 of them with two
  processes competing.
* A call holds 4 or 8 MB of VTCM and all of HMX, so sessions take turns. The time spent waiting is in `lock_us`.

## ABI

`blood_hmx_skel_handle_invoke`, little-endian structs. Results of an operation are in its response; the FastRPC call
itself fails only for malformed envelopes.

| method | in | out | scalars |
|---|---|---|---|
| 2 probe | | `Probe`, 128 bytes | 0x02000100 |
| 3 exec | `Req`, 64 bytes | `Rsp`, 128 bytes | 0x03010100 |
| 4 map | `{i32 fd, u32 bytes}` | `{u32 buf, i32 status}` | 0x04010100 |
| 5 unmap | `{u32 buf, u32 0}` | `{i32 status, u32 0}` | 0x05010100 |
| 6 parakeet | `ParakeetReq`, 96 bytes | `ParakeetRsp`, 64 bytes | 0x06010100 |

Method 6 runs all layers of a Parakeet encoder in one call. `parakeet_dsp.h` has its structs, the layout of its tensors,
the size of its scratch memory and a rule for where the host may put things in `io_buf`.

`Req`, `Rsp` and `Probe` are defined in `blood_hmx_skel.c` and mirrored in `main.blood`.

Ops: 1 HMX int8, 2 HVX int8, 3 HMX fp16, 4 HVX fp16, 5 DMA only; 6 to 8 are described below. Flags: 1 the CPU has not written A since the last call,
2 the same for W, 4 `RESIDUAL`. M is at most 1024, K a multiple of 32 up to 32768, N a multiple of 64; offsets are
multiples of 128. C is int32 or fp32.

* A is row-major, int8 or fp16.
* W is packed 64 outputs at a time. Element (k, n), with g = 4 for int8 and 2 for fp16, is number
  `n/64*64*K + (k/32*2 + n%64/32)*1024 + k%32/g*32*g + n%32*g + k%g`.
* For int8, the sums of the N columns of W follow it as int32.

### Ops 6 to 8: native weight formats

| op | W | K | offset of W |
|---|---|---|---|
| 6 `OP_HMX_TERN_PULI` | `[q2 \| g \| s \| r]`, the blob of `OP_TERN_PULI_GEMV` in `../dsp/ABI.md` | multiple of 128 | multiple of 4 |
| 7 `OP_HMX_Q8_0` | GGUF rows, 34 bytes per 32 weights | multiple of 32 | any |
| 8 `OP_HMX_Q4_K` | GGUF rows, 144 bytes per 256 weights | multiple of 256 | any |

* `m` is the number of tokens B, 1 to 1024. `k` is at most 32768. `n` is 1 to 262144, not only multiples of 64.
* `a` is X, fp32 `[B, K]`, row-major. For Puli it is already rotated. `out` is Y, fp32 `[B, N]`, **row-major**: token b's
  outputs are the N values from b * N on. Both offsets are multiples of 128. Y must not overlap X or W.
* W is row-major by output: N rows of K weights, as in the file. In the Puli blob each section starts at a multiple of 256
  bytes from the start of W. A gain is for 16 columns and a scale for 128.
* `reps` is 1, `threads` 0. Flags 1 and 2 apply. Pass 2 (`W_CLEAN`) on every call but the first, or each call spends time
  on flushing W from the cache.
* X must be finite. It is scaled per token, so tokens may differ in size. In Q4_K the two fp16 scales of a block must not
  be negative, as the GGUF quantizer writes them.
* Batches that do not fit in VTCM are split into passes, which read W again. `AEE_ENOMEMORY` if not even 32 tokens fit.
* `Rsp`: `n_slots` is the number of chunks K was split into. `hmx_pcycles` is the time HMX was busy, with readouts;
  `unpack_us` and `dma_wait_us` are averages over the four workers. `macs` is B * K * N.
* The deadline of 300 ms per wait and the cached VTCM reservation are the same as for the other ops.
