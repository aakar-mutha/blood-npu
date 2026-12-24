# Blood HTP skel ABI

Host-side contract for `build/libblood_htp_v73.so` (source: `blood_htp_skel.c`). All integers and floats are little-endian. All structs are naturally aligned with no implicit padding.

## Loading

URI passed to `remote_handle64_open`:

```
file:///libblood_htp_v73.so?blood_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp
```

DSP entry point (handle64 convention, three arguments):

```c
int blood_htp_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra);
```

Host sequence, all from `libcdsprpc.dll`:

1. Set `ADSP_LIBRARY_PATH` to the directory holding `libblood_htp_v73.so` and `blood_htp.cat`, before the DLL loads.
2. Load `libcdsprpc.dll` from the `qcnspmcdm` driver's directory under `C:\Windows\System32\DriverStore\FileRepository\qcnspmcdm8380.inf_arm64_*\`. Find the exact directory from the service's image path; more than one driver package ships this DLL.
3. `remote_session_control(2 /* DSPRPC_CONTROL_UNSIGNED_MODULE */, &{int32 domain = 3, int32 enable = 1}, 8)`. Required: without it, open fails with `0xE` on this machine.
4. `remote_handle64_open(uri, &h)`. This issues method 0 for you.
5. `remote_handle64_invoke(h, sc, pra)` for methods 2 to 6.
6. `remote_handle64_close(h)`. This issues method 1 for you.

```c
int   remote_session_control(uint32_t req, void *data, uint32_t datalen);
int   remote_handle64_open(const char *uri, uint64_t *h);
int   remote_handle64_invoke(uint64_t h, uint32_t sc, remote_arg *pra);
int   remote_handle64_close(uint64_t h);
void *rpcmem_alloc(int heap /* 25 */, uint32_t flags /* 1 */, int size);
int   rpcmem_to_fd(void *p);
void  rpcmem_free(void *p);
int   fastrpc_mmap(int domain /* 3 */, int fd, void *addr, int offset, size_t len, int flags);
int   fastrpc_munmap(int domain /* 3 */, int fd, void *addr, size_t len);
```

### `remote_arg` on the ARM64 host: 16-byte union

| Offset | Size | Field |
|---|---|---|
| 0 | 8 | `buf.pv` pointer, or `h64` |
| 8 | 8 | `buf.nLen` byte count |

(On the DSP it is 8 bytes. FastRPC converts.)

### `sc` encoding

`REMOTE_SCALARS_MAKEX(attr, method, nIn, nOut, hIn, hOut)` =
`attr<<29 | method<<24 | nIn<<16 | nOut<<8 | hIn<<4 | hOut`

**`pra[]` order is fixed by FastRPC: all inputs, then all outputs, then handles in, then handles out.** Direction is decided only by position.

## Methods

| ID | Name | `MAKEX(...)` | `sc` | `pra[]` |
|---|---|---|---|---|
| 0 | open | `(0,0,2,0,0,1)` | `0x00020001` | `[0]` in: `u32 uri_len` (with NUL), `[1]` in: URI, `[2]` out: `h64` |
| 1 | close | `(0,1,0,0,1,0)` | `0x01000010` | `[0]` in: `h64` |
| 2 | hwinfo | `(0,2,0,1,0,0)` | `0x02000100` | `[0]` out: `BloodHwInfo` |
| 3 | exec_op | `(0,3,1+I,1+O,0,0)` | see below | see below |
| 4 | map_buf | `(0,4,1,1,0,0)` | `0x04010100` | `[0]` in: `BloodMapReq`, `[1]` out: `BloodMapRsp` |
| 5 | unmap_buf | `(0,5,1,1,0,0)` | `0x05010100` | `[0]` in: `BloodUnmapReq`, `[1]` out: `BloodUnmapRsp` |
| 6 | exec_batch | `(0,6,1,1,0,0)` | `0x06010100` | `[0]` in: `BloodOpReq[N]`, `[1]` out: `BloodBatchRsp` |

Do not invoke methods 0 and 1 yourself; use `remote_handle64_open` / `_close`. Close unmaps anything still mapped.

### exec_op layout

With `I` inline input data buffers and `O` inline output data buffers:

| Index | Content |
|---|---|
| `pra[0]` | in: `BloodOpReq` |
| `pra[1 .. I]` | in: inline input 0 .. I-1 |
| `pra[1+I]` | out: `BloodOpRsp` |
| `pra[2+I .. 1+I+O]` | out: inline output 0 .. O-1 |

| Case | I | O | `sc` |
|---|---|---|---|
| `OP_PING`, or all operands mapped | 0 | 0 | `0x03010100` |
| all operands inline (a, b, out) | 2 | 1 | `0x03030200` |
| weights mapped, x and y inline | 1 | 1 | `0x03020200` |

So the response is `pra[1]` only when there is no inline input data.

Inline data buffers must be ordinary memory. A pointer into a buffer registered with `fastrpc_mmap` makes `remote_handle64_invoke` fail with `0x200`; use a mapped reference for those.

### exec_batch layout

Runs N ops in one FastRPC round trip.

| Index | `nLen` | Content |
|---|---|---|
| `pra[0]` | `N * 64`, N >= 1 | in: `BloodOpReq[N]`, packed. Op `i` is at byte `i * 64` |
| `pra[1]` | 24 or more | out: `BloodBatchRsp` |

- Ops run strictly in order, so an op may read what an earlier one wrote.
- Every operand must be mapped. There are no inline data buffers, so an inline `BloodRef` fails that op with `AEE_EBADPARM`.
- The batch stops at the first op that fails. `status` is that op's status and `ops_completed` its index. Earlier outputs are valid, later ops did not run. On success `status` is 0 and `ops_completed` is N.
- `OP_PING` is allowed. It does nothing and counts as completed; its `val` is not returned.
- `flags` apply per op, as in exec_op. To chain ops cheaply, set `BLOOD_F_OUT_NOFLUSH` on the producer and the matching CLEAN flag on the consumer. Leave NOFLUSH off for outputs the CPU reads after the batch.
- An `nLen` of `pra[0]` that is 0 or not a multiple of 64 is a malformed call: the invoke itself returns nonzero.

## Structs

### BloodHwInfo, 32 bytes

| Offset | Type | Field | Value on this machine |
|---|---|---|---|
| 0 | u32 | magic | `0x424C4431` (bytes in memory: `31 44 4C 42`) |
| 4 | u32 | arch | 73 |
| 8 | u32 | n_hvx | 4 (128-byte HVX units) |
| 12 | u32 | n_hmx | 1 if the HMX resource API is available, else 0. There is no HMX count query |
| 16 | u64 | vtcm_size_bytes | 8388608 |
| 24 | u64 | reserved | currently the DSP time in microseconds |

### BloodRef, 8 bytes

| Offset | Type | Field | Meaning |
|---|---|---|---|
| 0 | u32 | buf | Bit 31 set: a `buf_id` from map_buf, used as returned. Bit 31 clear: inline index, 0-based, counted among inline inputs for `a`/`b` and among inline outputs for `out` |
| 4 | u32 | off | byte offset into that buffer |

### BloodOpReq, 64 bytes

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | op |
| 4 | u32 | flags |
| 8 | u32 | m |
| 12 | u32 | n |
| 16 | u32 | k |
| 20 | f32 | eps |
| 24 | u32 | val |
| 28 | u32 | reserved0 (0) |
| 32 | BloodRef | a |
| 40 | BloodRef | b |
| 48 | BloodRef | out |
| 56 | u32[2] | reserved1 (0) |

### BloodOpRsp, 32 bytes

| Offset | Type | Field |
|---|---|---|
| 0 | i32 | status (0 = success) |
| 4 | u32 | val (`OP_PING`: request `val + 1`; otherwise 0) |
| 8 | u64 | dsp_time_us, at completion |
| 16 | u64 | elapsed_us on the DSP |
| 24 | u64 | elapsed_pcycles on the DSP |

### BloodBatchRsp, 24 bytes

| Offset | Type | Field |
|---|---|---|
| 0 | i32 | status: 0, or the status of the op that failed |
| 4 | u32 | ops_completed: ops that succeeded, also the index of the op that failed |
| 8 | u64 | total_dsp_us, for the whole batch |
| 16 | u64 | total_pcycles, for the whole batch |

### BloodMapReq, BloodMapRsp, BloodUnmapReq, BloodUnmapRsp: 8 bytes each

| Struct | Offset 0 | Offset 4 |
|---|---|---|
| BloodMapReq | i32 fd | u32 size (1 .. 2^31-1) |
| BloodMapRsp | u32 buf_id (0 on failure) | i32 status |
| BloodUnmapReq | u32 buf_id | u32 reserved (0) |
| BloodUnmapRsp | i32 status | u32 reserved |

## Ops

Matrices are dense, row-major. `f32` operands must be 4-byte aligned. Dimensions must be 1 .. 2^28.

| ID | Op | Dims | a | b | out |
|---|---|---|---|---|---|
| 0 | `OP_PING` | | | | |
| 1 | `OP_VEC_ADD_F32` | n | f32[n] | f32[n] | f32[n] = a + b |
| 2 | `OP_MATMUL_F32` | m, n, k | f32[m][k] | f32[n][k] (already transposed) | f32[m][n], `out[i][j] = dot(a[i], b[j])` |
| 3 | `OP_GEMV_Q8_0` | m, n (n % 32 == 0) | q8_0[m][n/32] weights | f32[n] | f32[m] |
| 4 | `OP_RMSNORM_F32` | m rows, n, eps | f32[m][n] | f32[n] weights, shared by all rows | f32[m][n] = `x / sqrt(mean(x^2) + eps) * w` |
| 5 | `OP_GEMV_Q4_0` | m, n (n % 32 == 0) | q4_0[m][n/32] weights | f32[n] | f32[m] |
| 6 | `OP_TERN_PULI_GEMV` | m, n (n % 128 == 0) | ternary weights, one blob: see below | f32[n] | f32[m] |

`block_q8_0` is 34 bytes with no padding: fp16 scale `d` at offset 0, `int8 qs[32]` at offset 2. A row is `n / 32 * 34` bytes. Weight `i` is `d * qs[i]`.

`block_q4_0` is 18 bytes with no padding: fp16 scale `d` at offset 0, `uint8 qs[16]` at offset 2. For `i` in 0 .. 15, the low nibble of `qs[i]` is `q[i]` and the high nibble is `q[i + 16]`. Weight `i` is `d * (q[i] - 8)`. A row is `n / 32 * 18` bytes.

The q8_0 and q4_0 GEMVs quantize `x` to q8_0 on the DSP, then use integer dot products. Their weights need no alignment.

### `OP_TERN_PULI_GEMV`

`out = W * b` for a `glimmer-ternary-v1` matrix with M = `m` rows and K = `n` columns (request field `n`, as in the other GEMVs; `k` is unused):

```
W[r][c] = trit(r, c) * GAIN[gain(r, c / 16)] * 2^((scale(r, c / 128) - 128) / 24) * row[r]
GAIN = { 0.62, 0.86, 1.12, 1.48 }
```

`b` is the input after any rotation. The op does not do the Walsh-Hadamard transform.

**Blob.** `a` points to four arrays, `[q2 | g | s | r]`, in one contiguous buffer. This is the layout `puli_gpu/codec.blood` uses, so with the same offsets one buffer serves the GPU and the NPU without a copy.

| Array | Type | Bytes | Offset from `a` | Content |
|---|---|---|---|---|
| q2 | u32 | `M * K / 4` | 0 | `K / 16` words per row. Column `c` is bits `2j+1 : 2j`, `j = c % 16`, of word `r * (K / 16) + c / 16`. Codes: `00` = 0, `01` = +1, `11` = -1. `10` is invalid |
| g | u8 | `M * K / 64` | `up(q2 + M * K / 4)` | `K / 64` bytes per row. The gain index of columns `16w .. 16w+15` is bits `2i+1 : 2i`, `i = w % 4`, of byte `r * (K / 64) + w / 4` |
| s | u8 | `M * K / 128` | `up(g + M * K / 64)` | `K / 128` bytes per row, one per 128 columns |
| r | f32 | `M * 4` | `up(s + M * K / 128)` | row factors |

`up(x)` rounds the offset up to a multiple of 256. Offsets count from `a`, not from the start of the mapping. The blob ends right after `r`: `r + M * 4` bytes, with no padding after it. Its bytes must all lie within the mapping.

`a` must be 4-byte aligned. Put it on a 256-byte boundary if the GPU binds the arrays separately, and on 128 for speed.

**Quantization of x**, done once per call on the DSP. For each group of 16 elements:

```
top  = max |x| over all of x           (x quantizes to zeros if top < 2^-126)
rel  = min(256, floor(max|x in group| / top * 256 * (1 - 2^-16)) + 1)
unit = top * rel / (127 * 256)
q    = round(x / unit), halves away from zero          (int8)
```

So an element is off by at most `unit / 2`: 1/254 of its group's maximum, plus up to 1/65024 of the overall one. The rest is exact integer arithmetic up to the sum of each 128-column block (the gains are 31, 43, 56 and 74 fiftieths), then float. Relative to `sum(|W * x|)` of a row, the result is within 1e-6 of exact arithmetic on the quantized `x`. Against the unquantized `x` it was within 3e-3 in all tests, and closer for larger K.

Memory: a K beyond roughly a million columns may return `AEE_ENOMEMORY`, as may any K if the DSP heap is short and VTCM is taken.

Overlap: `OP_VEC_ADD_F32` allows `out == a` or `out == b`; `OP_RMSNORM_F32` allows `out == a`. Any other overlap of `out` with an input is rejected.

Arithmetic runs in HVX qfloat, so results are not bit-identical to IEEE, and Inf/NaN inputs give meaningless results.

## Mapped buffers

1. `p = rpcmem_alloc(25, 1, size)`, `fd = rpcmem_to_fd(p)`
2. `fastrpc_mmap(3, fd, p, 0, size, 3 /* FASTRPC_MAP_FD_DELAYED */)`. Flag 2 (`FASTRPC_MAP_FD`) also works.
3. map_buf `{fd, size}` gives `buf_id`. Up to 64 mappings per handle.
4. Use `{buf_id, off}` in any `BloodRef`.
5. unmap_buf, then `fastrpc_munmap(3, fd, p, size)`, then `rpcmem_free(p)`

By default exec_op invalidates DSP caches over mapped inputs before the op, and flushes a mapped output after it. `flags` skips that work:

| Bit | Name | Use when |
|---|---|---|
| `1` | `BLOOD_F_A_CLEAN` | the CPU has not written `a` since the DSP last synced it (weights, after the first op on them) |
| `2` | `BLOOD_F_B_CLEAN` | same, for `b` |
| `4` | `BLOOD_F_OUT_NOFLUSH` | only the DSP will read `out` next. That op must then set the CLEAN flag for it. Not for data that is next used as GEMV weights: those are read from DDR, past the DSP's cache |

Other bits must be 0. Start mapped outputs on a 128-byte boundary and do not let the CPU write to a 128-byte line that a mapped output touches: cache maintenance works on whole lines.

## Errors

Check both values:

1. The return of `remote_handle64_invoke`. Nonzero means FastRPC failed or the call was malformed (wrong `sc`, short struct, negative fd, size out of range, bad `buf_id` format). Outputs are undefined.
2. `status` in the response, for exec_op, exec_batch, map_buf and unmap_buf.

Operation errors are in `status` because the Windows FastRPC stack was observed to deliver a DSP return of `AEE_ENOSUCHMAP` to the host as 0.

| Code | Name | Meaning |
|---|---|---|
| `0x80000402` | `AEE_ENOMEMORY` | DSP heap or mapping slots exhausted |
| `0x8000040E` | `AEE_EBADPARM` | bad dimension, flag, reference, range, alignment or overlap |
| `0x80000414` | `AEE_EUNSUPPORTED` | unknown op or method |
| `0x80000401` | `AEE_EFAILED` | cache maintenance failed |
| `0x80000448` | `AEE_ENOSUCHMAP` | buf_id is not mapped |
| `0x80000465` | `AEE_EMMAP` | HAP_mmap failed, e.g. fd unknown to FastRPC |

Calls on one handle may come from several threads. All but exec_op with `OP_PING`, and hwinfo, are serialized per handle. Do not close a handle while a call on it is running.

## Performance

- An open session holds a vote for maximum DSP and bus clocks, which costs power. Close it when idle for long.
- GEMV and larger matmuls run on 4 threads: the FastRPC thread and 3 workers per session. Workers sleep between calls. Sessions and processes may compete for the NPU; each then gets slower, not wrong.
- Every GEMV takes 2 MB of VTCM during a call and gives it back before the call returns. If it gets none it still works, more slowly.
- Map GEMV weights. DMA then streams them from DDR to VTCM. Inline weights go through the L2 at about half the speed.
- `OP_TERN_PULI_GEMV` is limited by arithmetic, not by DDR: about 42 GB/s of blob for 19968x6656 (870 us), 38 for 6656x19968 (950 us), 38 for 4096x6656 (195 us) and 36 for 6656x4096 (205 us), DSP time. It is fastest if K is a multiple of 512, so that rows are whole vectors; Puli's all are.
- Set `BLOOD_F_A_CLEAN` for weights, or each op first cleans the cache over all of them.
- Rows that start on a 128-byte boundary are faster: align `a`, and prefer an `n` that makes a GEMV row, or a matmul's `k * 4`, a multiple of 128 bytes.
- Batch small ops: a FastRPC round trip costs about 100 us or more, a 256x1024 GEMV about 20 us.

`test-skel.ps1` checks all of this against a CPU reference on the NPU and prints speeds. Run it from native ARM64 PowerShell.
