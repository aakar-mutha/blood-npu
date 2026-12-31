// parakeet_dsp.h - M_PARAKEET: all layers of a Parakeet FastConformer encoder in one FastRPC call.
//
// Part of blood_hmx_skel.c, which includes it once, after native_mul(), resolve() and cache_sync(). The math is that of
// `encode` in ../parakeet/model.blood. Products with weights run on HMX through native_mul(), and those of the attention
// in fp16 on HMX in pk_attend(). Everything between them runs here in fp32 on four HVX threads, and stays in the DSP's
// cache instead of going back to the CPU.
//
// Tensors are row-major fp32. t = frames, d = d_model, e = d / n_heads. In w_buf:
//   *_w of a product  Q8_0, GGUF rows [outputs][inputs], 34 bytes per 32 weights, any offset
//   qkv_w, qkv_b      [3 d][d] and [3 d]: linear_q, linear_k, linear_v one below the other
//   pw1_w, pw1_b      [2 d][d] and [2 d]: values, then gates
//   pos_u, pos_v      [n_heads][e]
//   dw_taps, dw_shift [9][d] and [d]: the depthwise convolution with its batch norm folded in
// Every fp32 tensor starts at a multiple of 128 bytes. In io_buf, also at multiples of 128:
//   in                [t][sub_width] if there is pre_w, else [t][d], the finished input of the first layer: xscale is not used
//   dist              [2 t - 1][d], the encodings of the distances t - 1 down to -(t - 1)
//   out               [t][joint_hidden] if there is joint_enc, else [t][d]
//
// SCRATCH, the exact minimum of scratch_bytes. Every part is a multiple of 128 bytes:
//
//   scratch_bytes = 4 * (d_model * (8 * t - 2) + t * max(d_ff, 3 * d_model))
//
//   x      t * d               the residual stream
//   h      t * d               a module's normalized input, then what goes into its last matrix
//   wide   t * max(d_ff, 3 d)  a module's first product; its last one in attention and convolution
//   pos    (2 t - 1) * d       the distances after the layer's matrix
//   packed (4 t - 1) * d       only t * d of it is used: the gated input of the convolution. The attention once kept its
//                              keys, values and distances here, which are in VTCM now; the size is part of the ABI
//   For t = 315, d = 1024 and d_ff = 4096 that is 15,474,688 bytes; for t = 1024, 50,323,456.
//
// CACHE. Nothing is synced between operations, and on the way out only `out` is. So `scratch` may still have dirty lines in
// the DSP's cache after the call, which can be written back at any later time. The host must never use those bytes for
// anything else while io_buf is mapped: the places of in, dist, desc, out and scratch must not change with t.
//
// The call has no time limit of its own beyond the 300 ms of each wait. A host that wants shorter calls can split the
// layers over several: all but the last without joint_enc, all but the first without pre_w and with the previous out as in.

// ---------------------------------------------------------------------------- wire ABI

typedef struct {
    uint32_t ff1_w1, ff1_w2, qkv_w, out_w, pos_w, pw1_w, pw2_w, ff2_w1, ff2_w2;
    uint32_t norm_ff1_w, norm_ff1_b, ff1_b1, ff1_b2;
    uint32_t norm_attn_w, norm_attn_b, qkv_b, out_b, pos_u, pos_v;
    uint32_t norm_conv_w, norm_conv_b, pw1_b, dw_taps, dw_shift, pw2_b;
    uint32_t norm_ff2_w, norm_ff2_b, ff2_b1, ff2_b2;
    uint32_t norm_out_w, norm_out_b;
    uint32_t reserved;
} ParakeetLayerDesc;  // byte offsets in w_buf

typedef struct {
    uint32_t flags;            // F_A_CLEAN: in and dist. F_W_CLEAN: the matrices and the fp32 block
    uint32_t t;                // 1 to MAX_ROWS
    uint32_t d_model, d_ff;    // multiples of 32
    uint32_t n_heads;          // d_model / n_heads is a multiple of 32, at most 256
    uint32_t n_layers;         // 1 to PK_MAX_LAYERS
    uint32_t joint_hidden;     // multiple of 32
    uint32_t sub_width;        // multiple of 32. Not used without pre_w
    uint32_t w_buf, io_buf;    // two different buffers
    uint32_t desc_off;         // ParakeetLayerDesc[n_layers] in io_buf
    uint32_t w_f32_off, w_f32_bytes;  // the block of all fp32 tensors in w_buf, synced unless F_W_CLEAN
    uint32_t pre_w_off, pre_b_off;    // pre_encode.out, or PK_NONE
    float    xscale;
    uint32_t joint_enc_w_off, joint_enc_b_off;  // joint.enc, or PK_NONE
    uint32_t in_off, dist_off, out_off;
    uint32_t scratch_off, scratch_bytes;
    uint32_t reserved;
} ParakeetReq;

typedef struct {
    int32_t  status;       // AEE_*
    uint32_t layers_done;
    uint64_t total_us;
    uint64_t hmx_us;       // products, with their locks
    uint64_t hvx_us;       // the rest, with its locks
    uint64_t attn_us, conv_us;  // whole modules, products included
    uint64_t reserved[2];
} ParakeetRsp;

_Static_assert(sizeof(ParakeetLayerDesc) == 128, "abi");
_Static_assert(sizeof(ParakeetReq) == 96, "abi");
_Static_assert(sizeof(ParakeetRsp) == 64, "abi");

#define PK_NONE       0xffffffffu
#define PK_TAPS       9u
#define PK_MAX_LAYERS 256u
#define PK_HEAD_VECS  8u   // vectors in the longest head. pk_attention() needs 7.4 MB of VTCM for one of 1024 frames
#define PK_LANES      32u  // fp32 in a vector

// ---------------------------------------------------------------------------- fp32 vectors

INLINE HVX_Vector vadd_sf(HVX_Vector a, HVX_Vector b) { return sf_qf(Q6_Vqf32_vadd_VsfVsf(a, b)); }
INLINE HVX_Vector vsub_sf(HVX_Vector a, HVX_Vector b) { return sf_qf(Q6_Vqf32_vsub_VsfVsf(a, b)); }
INLINE HVX_Vector vmul_sf(HVX_Vector a, HVX_Vector b) { return mul_sf(a, b); }
INLINE HVX_Vector vqf32_fma(HVX_Vector acc, HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(a, b));
}
// a * b + c, all fp32
INLINE HVX_Vector vmuladd_sf(HVX_Vector a, HVX_Vector b, HVX_Vector c) {
    return sf_qf(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a, b), c));
}

// The sum of all lanes of a qf32 vector, as fp32 in every lane.
INLINE HVX_Vector vsum_qf32(HVX_Vector v) {
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, 4));
    return sf_qf(v);
}

INLINE HVX_Vector vtop_sf(HVX_Vector v) {
    for (int r = 64; r >= 4; r /= 2) v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, r));
    return v;
}

// The next two work on PK_WIDE vectors at once, one step of all of them after the other: a result can only be used two
// packets later, and one vector alone spends most of its time waiting. Measured: 2 is slower, and 6 is no faster.
#define PK_WIDE 4u
#define PK_EACH for (uint32_t i = 0; i < PK_WIDE; i++)

// v = e^v for v clamped to [-80, 80]. v = n ln 2 + r with |r| <= ln 2 / 2, and a minimax polynomial for e^r. r is found in
// integers, in units of 2^-24: a qf32 subtraction would drop the last bit of a large v, which is 1.5e-5 of the result.
INLINE void vexp_sf(HVX_Vector *v) {
    const HVX_Vector low = splat_sf(-80.0f), high = splat_sf(80.0f), half = splat_sf(0.5f), sign = Q6_V_vsplat_R((int) 0x80000000);
    const HVX_Vector per = splat_sf(1.44269504f), unit = splat_sf(0x1p-24f), up24 = Q6_V_vsplat_R(24 << 23);
    HVX_Vector       n[PK_WIDE], r[PK_WIDE], p[PK_WIDE];
    PK_EACH v[i] = Q6_Vsf_vmax_VsfVsf(v[i], low);
    PK_EACH v[i] = Q6_Vsf_vmin_VsfVsf(v[i], high);
    PK_EACH n[i] = Q6_Vqf32_vmpy_VsfVsf(v[i], per);
    PK_EACH n[i] = Q6_Vqf32_vadd_Vqf32Vsf(n[i], Q6_V_vor_VV(half, Q6_V_vand_VV(v[i], sign)));
    PK_EACH n[i] = sf_qf(n[i]);
    PK_EACH n[i] = __builtin_HEXAGON_V6_vconv_w_sf_128B(n[i]);  // truncates
    PK_EACH r[i] = __builtin_HEXAGON_V6_vconv_w_sf_128B(Q6_Vw_vadd_VwVw(v[i], up24));
    // ln 2 is 11629080 = 22713 * 512 + 24 units
    PK_EACH p[i] = Q6_Vw_vmpyi_VwRh(n[i], 22713 << 16 | 22713);
    PK_EACH p[i] = Q6_Vw_vasl_VwR(p[i], 9);
    PK_EACH r[i] = Q6_Vw_vsub_VwVw(r[i], p[i]);
    PK_EACH p[i] = Q6_Vw_vmpyi_VwRh(n[i], 24 << 16 | 24);
    PK_EACH r[i] = Q6_Vw_vsub_VwVw(r[i], p[i]);
    PK_EACH r[i] = sf_w(r[i]);
    PK_EACH p[i] = Q6_Vqf32_vmpy_VsfVsf(r[i], splat_sf(0.00829014461f * 0x1p-24f));
    PK_EACH r[i] = Q6_Vqf32_vmpy_VsfVsf(r[i], unit);
    // Every sum is between 0.04 and 1.5, and no term cancels another, so qf32 needs no rounding in between.
#define TERM(c)                                                              \
    PK_EACH p[i] = Q6_Vqf32_vadd_Vqf32Vsf(p[i], splat_sf(c));                \
    PK_EACH p[i] = Q6_Vqf32_vmpy_Vqf32Vqf32(p[i], r[i])
    TERM(0.0418988504f);
    TERM(0.166676447f);
    TERM(0.499991417f);
    TERM(0.999999702f);
#undef TERM
    PK_EACH p[i] = Q6_Vqf32_vadd_Vqf32Vsf(p[i], splat_sf(1.0f));
    PK_EACH p[i] = sf_qf(p[i]);
    PK_EACH v[i] = Q6_Vw_vadd_VwVw(p[i], Q6_Vw_vasl_VwR(n[i], 23));
}

// 1 / x for x in [1e-37, 1e37]. The first guess is within 5.8%. Two Newton steps would leave 1.1e-5, so the first step is a
// cubic one, which leaves 1.9e-4, and the second 3.8e-8. Each is a factor near 1, since a small term to add could underflow.
INLINE HVX_Vector vrecip_sf(HVX_Vector x) {
    const HVX_Vector one = splat_sf(1.0f);
    HVX_Vector       y   = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF127EA), x);
    HVX_Vector       w   = vsub_sf(one, vmul_sf(x, y));
    y = vmul_sf(y, vadd_sf(vmuladd_sf(w, w, w), one));
    w = vsub_sf(one, vmul_sf(x, y));
    return vmul_sf(y, vadd_sf(w, one));
}

// 1 / sqrt(x) for normal x > 0
INLINE HVX_Vector vrsqrt_sf(HVX_Vector x) {
    const HVX_Vector half = vmul_sf(x, splat_sf(0.5f));
    HVX_Vector       y    = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f3759df), Q6_Vuw_vlsr_VuwR(x, 1));
    for (uint32_t i = 0; i < 3; i++) y = vmul_sf(y, vsub_sf(splat_sf(1.5f), vmul_sf(half, vmul_sf(y, y))));
    return y;
}

// x = x / (1 + e^-g): sigmoid(g) for x = 1, silu(g) for x = g. The quotient is found as in vrecip_sf().
INLINE void vgate_sf(HVX_Vector *x, const HVX_Vector *g) {
    const HVX_Vector one = splat_sf(1.0f), sign = Q6_V_vsplat_R((int) 0x80000000), guess = Q6_V_vsplat_R(0x7EF127EA);
    HVX_Vector       e[PK_WIDE], y[PK_WIDE], w[PK_WIDE], v[PK_WIDE];
    PK_EACH e[i] = Q6_V_vxor_VV(g[i], sign);
    vexp_sf(e);
    PK_EACH e[i] = Q6_Vqf32_vadd_VsfVsf(e[i], one);
    PK_EACH e[i] = sf_qf(e[i]);
    PK_EACH y[i] = Q6_Vw_vsub_VwVw(guess, e[i]);
    PK_EACH w[i] = Q6_Vqf32_vmpy_VsfVsf(e[i], Q6_V_vxor_VV(y[i], sign));
    PK_EACH w[i] = Q6_Vqf32_vadd_Vqf32Vsf(w[i], one);
    PK_EACH w[i] = sf_qf(w[i]);
    PK_EACH v[i] = Q6_Vqf32_vmpy_VsfVsf(w[i], w[i]);
    PK_EACH v[i] = Q6_Vqf32_vadd_Vqf32Vsf(v[i], w[i]);
    PK_EACH v[i] = Q6_Vqf32_vadd_Vqf32Vsf(v[i], one);
    PK_EACH v[i] = sf_qf(v[i]);
    PK_EACH y[i] = Q6_Vqf32_vmpy_VsfVsf(y[i], v[i]);
    PK_EACH y[i] = sf_qf(y[i]);
    PK_EACH w[i] = Q6_Vqf32_vmpy_VsfVsf(e[i], Q6_V_vxor_VV(y[i], sign));
    PK_EACH w[i] = Q6_Vqf32_vadd_Vqf32Vsf(w[i], splat_sf(2.0f));
    PK_EACH x[i] = Q6_Vqf32_vmpy_VsfVsf(x[i], y[i]);
    PK_EACH x[i] = Q6_Vqf32_vmpy_Vqf32Vqf32(x[i], w[i]);
    PK_EACH x[i] = sf_qf(x[i]);
}

// Vector i of the n after `at`, or the last one: what is left of a row is filled up with copies of its last vector.
#define PK_AT(at, n) ((at) + i < (n) ? (at) + i : (n) - 1)

// ---------------------------------------------------------------------------- kernels
//
// Each runs on four threads at once, which take a few rows at a time. No thread waits for another.

// What a thread of the attention needs. Not on the stack: a FastRPC thread may have only 16 KB of it.
typedef struct {
    HVX_Vector hf[32], mid[32], words[32], share[2][MAX_ROWS / PK_LANES];
} PkDesk;

typedef struct {
    unsigned int next __attribute__((aligned(VLEN)));
    uint32_t     rows __attribute__((aligned(VLEN))), grain;
    uint32_t     t, d, heads;  // d: length of a row
    int          add;          // hvx_add_scaled_bias: to what is there already
    float        share;
    float       *out, *wide;
    const float *in, *w, *b, *u, *v;
    // The attention only. Its rows are 32 frames of a head, and `heads` those in VTCM, which start at head `first`.
    const struct PkAttn *attn;
    PkDesk      *desks;  // one per thread
    uint32_t     first;
} PkJob;

#define PK_ROWS(c, r)                                                                                                 \
    for (uint32_t from_; (from_ = ADD(&(c)->next, (c)->grain)) < (c)->rows;)                                          \
        for (uint32_t r = from_, to_ = (c)->rows - from_ < (c)->grain ? (c)->rows : from_ + (c)->grain; r < to_; r++)

#define PK_VECTORS(p, row, len) ((HVX_Vector *) (p) + (size_t) (row) * ((len) / PK_LANES))
#define PK_CONST(p, row, len)   ((const HVX_Vector *) (p) + (size_t) (row) * ((len) / PK_LANES))

// Fetches the next row, and at the start of a run of rows also this one. The pointer is only a hint and may lie outside.
INLINE void pk_ahead(const PkJob *c, const HVX_Vector *row, uint32_t r, uint32_t len) {
    if (r % c->grain == 0) prefetch(row, len * 4);
    if (r + 1 < c->rows) prefetch(row + len / PK_LANES, len * 4);
}

// out = (in - mean) / sqrt(variance + 1e-5) * w + b, by row. Taking the mean off first costs a pass, but keeps the
// variance exact.
static __attribute__((noinline)) void hvx_layernorm(void *arg, uint32_t tid) {
    PkJob            *c = arg;
    const uint32_t    n = c->d / PK_LANES;
    const HVX_Vector *w = PK_CONST(c->w, 0, 0), *b = PK_CONST(c->b, 0, 0);
    const HVX_Vector  each = vrecip_sf(splat_sf((float) c->d)), eps = splat_sf(1.0e-5f);
    (void) tid;
    PK_ROWS(c, r) {
        const HVX_Vector *x = PK_CONST(c->in, r, c->d);
        HVX_Vector       *y = PK_VECTORS(c->out, r, c->d), sum = Q6_V_vzero(), square = Q6_V_vzero();
        pk_ahead(c, x, r, c->d);
        for (uint32_t i = 0; i < n; i++) sum = Q6_Vqf32_vadd_Vqf32Vsf(sum, x[i]);
        const HVX_Vector mean = vmul_sf(vsum_qf32(sum), each);
        for (uint32_t i = 0; i < n; i++) {
            const HVX_Vector v = vsub_sf(x[i], mean);
            square = vqf32_fma(square, v, v);
        }
        const HVX_Vector scale = vrsqrt_sf(vmuladd_sf(vsum_qf32(square), each, eps));
#pragma clang loop unroll_count(4)
        for (uint32_t i = 0; i < n; i++) y[i] = vmuladd_sf(vmul_sf(vsub_sf(x[i], mean), scale), w[i], b[i]);
    }
}

// out = silu(out + b)
static __attribute__((noinline)) void hvx_bias_silu(void *arg, uint32_t tid) {
    PkJob            *c = arg;
    const uint32_t    n = c->d / PK_LANES;
    const HVX_Vector *b = PK_CONST(c->b, 0, 0);
    (void) tid;
    PK_ROWS(c, r) {
        HVX_Vector *y = PK_VECTORS(c->out, r, c->d);
        pk_ahead(c, y, r, c->d);
        for (uint32_t at = 0; at < n; at += PK_WIDE) {
            HVX_Vector v[PK_WIDE];
            PK_EACH v[i] = vadd_sf(y[PK_AT(at, n)], b[PK_AT(at, n)]);
            vgate_sf(v, v);
            PK_EACH y[PK_AT(at, n)] = v[i];
        }
    }
}

// out = share (in + b), plus out if c->add
static __attribute__((noinline)) void hvx_add_scaled_bias(void *arg, uint32_t tid) {
    PkJob            *c = arg;
    const uint32_t    n = c->d / PK_LANES;
    const HVX_Vector *b = PK_CONST(c->b, 0, 0);
    const HVX_Vector  share = splat_sf(c->share);
    (void) tid;
    PK_ROWS(c, r) {
        const HVX_Vector *x = PK_CONST(c->in, r, c->d);
        HVX_Vector       *y = PK_VECTORS(c->out, r, c->d);
        pk_ahead(c, x, r, c->d);
        if (c->add) {
            pk_ahead(c, y, r, c->d);
#pragma clang loop unroll_count(4)
            for (uint32_t i = 0; i < n; i++) y[i] = vmuladd_sf(vadd_sf(x[i], b[i]), share, y[i]);
        } else {
#pragma clang loop unroll_count(4)
            for (uint32_t i = 0; i < n; i++) y[i] = vmul_sf(vadd_sf(x[i], b[i]), share);
        }
    }
}

// out += b
static __attribute__((noinline)) void hvx_add_bias(void *arg, uint32_t tid) {
    PkJob            *c = arg;
    const uint32_t    n = c->d / PK_LANES;
    const HVX_Vector *b = PK_CONST(c->b, 0, 0);
    (void) tid;
    PK_ROWS(c, r) {
        HVX_Vector *y = PK_VECTORS(c->out, r, c->d);
        pk_ahead(c, y, r, c->d);
#pragma clang loop unroll_count(4)
        for (uint32_t i = 0; i < n; i++) y[i] = vadd_sf(y[i], b[i]);
    }
}

// out = (wide[0..d] + b[0..d]) sigmoid(wide[d..2 d] + b[d..2 d])
static __attribute__((noinline)) void hvx_bias_glu(void *arg, uint32_t tid) {
    PkJob            *c = arg;
    const uint32_t    n = c->d / PK_LANES;
    const HVX_Vector *b = PK_CONST(c->b, 0, 0);
    (void) tid;
    PK_ROWS(c, r) {
        const HVX_Vector *x = PK_CONST(c->wide, r, 2 * c->d);
        HVX_Vector       *y = PK_VECTORS(c->out, r, c->d);
        pk_ahead(c, x, r, 2 * c->d);
        for (uint32_t at = 0; at < n; at += PK_WIDE) {
            HVX_Vector v[PK_WIDE], g[PK_WIDE];
            PK_EACH v[i] = vadd_sf(x[PK_AT(at, n)], b[PK_AT(at, n)]);
            PK_EACH g[i] = vadd_sf(x[n + PK_AT(at, n)], b[n + PK_AT(at, n)]);
            vgate_sf(v, g);
            PK_EACH y[PK_AT(at, n)] = v[i];
        }
    }
}

// out[r] = silu(b + sum over k of w[k] in[r + k - 4]), channel by channel. Frames outside the input are zero.
static __attribute__((noinline)) void hvx_dwconv9_silu(void *arg, uint32_t tid) {
    PkJob            *c = arg;
    const uint32_t    n = c->d / PK_LANES, side = PK_TAPS / 2;
    const HVX_Vector *b = PK_CONST(c->b, 0, 0);
    (void) tid;
    PK_ROWS(c, r) {
        const uint32_t    first = r < side ? side - r : 0, last = c->t - r > side ? PK_TAPS : c->t - r + side;
        const HVX_Vector *x = PK_CONST(c->in, r + first - side, c->d), *w = PK_CONST(c->w, first, c->d);
        HVX_Vector       *y = PK_VECTORS(c->out, r, c->d);
        if (r + side < c->t) prefetch(PK_CONST(c->in, r + side, c->d), c->d * 4);
        for (uint32_t at = 0; at < n; at += PK_WIDE) {
            HVX_Vector v[PK_WIDE];
            PK_EACH v[i] = Q6_Vqf32_vmpy_VsfVsf(w[PK_AT(at, n)], x[PK_AT(at, n)]);
            for (uint32_t k = 1; k < last - first; k++) PK_EACH v[i] = vqf32_fma(v[i], w[k * n + PK_AT(at, n)], x[k * n + PK_AT(at, n)]);
            PK_EACH v[i] = sf_qf(Q6_Vqf32_vadd_Vqf32Vsf(v[i], b[PK_AT(at, n)]));
            vgate_sf(v, v);
            PK_EACH y[PK_AT(at, n)] = v[i];
        }
    }
}

// ---- attention. For each head, with q = x W_q + b, k and v likewise, and p the encodings of the distances:
//
//   score[i][j] = ((q[i] + pos_u) . k[j] + (q[i] + pos_v) . p[t - 1 - i + j]) / sqrt(e),  out = softmax(score) v
//
// That is three products of matrices, which run on HMX in fp16. HVX only makes their tiles, shifts the second one's rows,
// takes the softmax and reads the result. Against the same attention in fp32, the rms error of a layer's result is 1.1e-3
// of its rms on average and 2.3e-3 at worst, for 3 to 315 frames.
//
// Everything lies in VTCM, for as many heads at a time as fit. Per head, in tiles as hmx_mul_f16() wants them:
//   q_u, q_v  activations  [rows][32 frames][e], the queries plus pos_u and pos_v
//   k, p      weights      outputs are the frames, and the distances in the order of `pos`; inputs the head's e numbers
//   v         weights      outputs are the head's e numbers, inputs the frames
//   score     results      [rows][32 frames][frames]: q_u k^T. The softmax replaces it, tile by tile, as activations for v
//   shift     results      [rows][32 frames][64 near]: q_v p^T for those distances only that the 32 frames need. Then `out`
// The e numbers have the order 0, 32, 1, 33, ... in q, k and p, which saves a shuffle in each.

#define PK_SCORE_DOWN 16u  // the products q k^T and q p^T leave HMX divided by this, far from the largest fp16

typedef struct PkAttn {
    uint8_t *base;               // of the first head
    uint32_t t, e;               // e: vectors of fp32 in a head
    uint32_t rows;               // blocks of 32 frames
    uint32_t deep;               // tiles over a head: e, rounded up to even
    uint32_t keys, dists, near;  // blocks of 64 outputs: over the frames, all distances, those of 32 queries
    uint32_t q_u, q_v, k, p, v, score, shift, bytes;  // offsets within a head, and its size
} PkAttn;

static void pk_attn_layout(PkAttn *a, uint32_t t, uint32_t e) {
    a->t = t, a->e = e, a->deep = up(e, 2);
    a->rows  = (t + 31) / 32;
    a->keys  = (t + 63) / 64;
    a->dists = (2 * t - 1 + 63) / 64;
    // The first distance is up to 31 + 63 past the start of its block, and one tile more is read than is used.
    a->near = (a->rows + 4) / 2;
    const uint32_t block = a->deep * 2 * ACT_BYTES, shift = a->near * 2 > a->deep ? a->near * 2 : a->deep;
    a->q_u   = 0;
    a->q_v   = a->q_u + a->rows * a->deep * ACT_BYTES;
    a->k     = a->q_v + a->rows * a->deep * ACT_BYTES;
    a->p     = a->k + a->keys * block;
    a->v     = a->p + a->dists * block;
    a->score = a->v + a->deep / 2 * a->rows * 2 * ACT_BYTES;
    a->shift = a->score + a->rows * a->keys * 2 * ACT_BYTES;
    a->bytes = a->shift + a->rows * shift * ACT_BYTES;
}

INLINE uint8_t *pk_score_at(const PkAttn *a, uint32_t head, uint32_t row) {
    return a->base + (size_t) head * a->bytes + a->score + (size_t) row * a->keys * 2 * ACT_BYTES;
}
INLINE uint8_t *pk_shift_at(const PkAttn *a, uint32_t head, uint32_t row) {
    return a->base + (size_t) head * a->bytes + a->shift + (size_t) row * a->near * 2 * ACT_BYTES;
}
INLINE uint8_t *pk_out_at(const PkAttn *a, uint32_t head, uint32_t row) {
    return a->base + (size_t) head * a->bytes + a->shift + (size_t) row * a->deep * ACT_BYTES;
}
// The first block of distances for the queries from 32 * row on.
INLINE uint32_t pk_near(const PkAttn *a, uint32_t row) {
    const uint32_t last = row * 32 + 31 < a->t ? row * 32 + 31 : a->t - 1;
    return (a->t - 1 - last) / 64;
}

#define PK_TILE(tiles, n, row) ((HVX_Vector *) ((uint8_t *) (tiles) + (size_t) (n) * ACT_BYTES) + (row) / 2)

// fp16 of two vectors of qf32, taking turns
INLINE HVX_Vector hf_qf(HVX_Vector even, HVX_Vector odd) { return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(odd, even)); }
INLINE HVX_VectorPair qf_hf(HVX_Vector v) { return Q6_Wqf32_vmpy_VhfVhf(v, Q6_Vh_vsplat_R(0x3C00)); }

INLINE void pk_box(const HVX_Vector *p, uint32_t bytes, uint32_t rows, uint32_t stride) {
    Q6_l2fetch_AP((void *) p, (int64_t) (((uint64_t) stride << 32) | bytes << 16 | rows));
}

// Weight tiles whose outputs 32 * group and up are the `have` rows of x + b.
INLINE void pk_outputs(const PkAttn *a, PkDesk *desk, uint8_t *tiles, uint32_t group, const HVX_Vector *x, const HVX_Vector *b,
                       uint32_t stride, uint32_t have) {
    tiles += (size_t) (group / 2) * a->deep * 2 * ACT_BYTES;
    for (uint32_t c = 0; c < a->e; c += 2) {
        const int        two = c + 1 < a->e;
        const HVX_Vector zero = Q6_V_vzero(), b0 = b ? b[c] : zero, b1 = b && two ? b[c + 1] : zero;
        for (uint32_t r = 0; r < 32; r++) {
            const HVX_Vector *from = x + (size_t) r * stride + c;
            desk->hf[r] = r < have ? hf_qf(Q6_Vqf32_vadd_VsfVsf(from[0], b0), two ? Q6_Vqf32_vadd_VsfVsf(from[1], b1) : zero) : zero;
        }
        transpose(desk->words, (const uint8_t *) desk->hf, VLEN, desk->mid);
        HVX_Vector *y0 = PK_TILE(tiles, 2 * c + group % 2, 0), *y1 = PK_TILE(tiles, 2 * c + 2 + group % 2, 0);
        for (uint32_t i = 0; i < 16; i++) y0[i] = desk->words[i], y1[i] = desk->words[16 + i];
    }
}

// Makes the tiles of q, k and v for 32 frames of one head, or those of p for 32 distances.
static __attribute__((noinline)) void hvx_attn_tiles(void *arg, uint32_t tid) {
    PkJob         *c = arg;
    const PkAttn  *a = c->attn;
    const uint32_t e = a->e, n = c->d / PK_LANES, each = c->rows / c->heads;
    PkDesk        *desk = &c->desks[tid];
    PK_ROWS(c, unit) {
        const uint32_t head = unit / each, i = unit % each, at = (c->first + head) * e;
        uint8_t       *tiles = a->base + (size_t) head * a->bytes;
        if (i >= a->rows) {
            const uint32_t    g = i - a->rows, have = 2 * a->t - 1 - g * 32 < 32 ? 2 * a->t - 1 - g * 32 : 32;
            const HVX_Vector *x = PK_CONST(c->in, g * 32, c->d) + at;
            pk_box(x, e * VLEN, have, c->d * 4);
            pk_outputs(a, desk, tiles + a->p, g, x, NULL, n, have);
            continue;
        }
        const uint32_t    have = a->t - i * 32 < 32 ? a->t - i * 32 : 32;
        const HVX_Vector *x = PK_CONST(c->wide, i * 32, 3 * c->d) + at, *b = PK_CONST(c->b, 0, 0) + at;
        const HVX_Vector *u = PK_CONST(c->u, 0, 0) + at, *w = PK_CONST(c->v, 0, 0) + at;
        for (uint32_t j = 0; j < 3; j++) pk_box(x + j * n, e * VLEN, have, 3 * c->d * 4);

        uint8_t *q_u = tiles + a->q_u + (size_t) i * a->deep * ACT_BYTES, *q_v = tiles + a->q_v + (size_t) i * a->deep * ACT_BYTES;
        for (uint32_t r = 0; r < have; r += 2) {
            const HVX_Vector *x0 = x + (size_t) r * 3 * n, zero = Q6_V_vzero();
            const HVX_Vector *x1 = r + 1 < have ? x0 + 3 * n : x0;
            for (uint32_t k = 0; k < e; k += 2) {
                const int      two = k + 1 < e;
                HVX_Vector     q[4], h[4];
                q[0] = Q6_Vqf32_vadd_VsfVsf(x0[k], b[k]), q[2] = Q6_Vqf32_vadd_VsfVsf(x1[k], b[k]);
                q[1] = two ? Q6_Vqf32_vadd_VsfVsf(x0[k + 1], b[k + 1]) : zero, q[3] = two ? Q6_Vqf32_vadd_VsfVsf(x1[k + 1], b[k + 1]) : zero;
                const HVX_Vector u0 = u[k], u1 = two ? u[k + 1] : zero, w0 = w[k], w1 = two ? w[k + 1] : zero;
                h[0] = hf_qf(Q6_Vqf32_vadd_Vqf32Vsf(q[0], u0), Q6_Vqf32_vadd_Vqf32Vsf(q[1], u1));
                h[1] = hf_qf(Q6_Vqf32_vadd_Vqf32Vsf(q[2], u0), Q6_Vqf32_vadd_Vqf32Vsf(q[3], u1));
                h[2] = hf_qf(Q6_Vqf32_vadd_Vqf32Vsf(q[0], w0), Q6_Vqf32_vadd_Vqf32Vsf(q[1], w1));
                h[3] = hf_qf(Q6_Vqf32_vadd_Vqf32Vsf(q[2], w0), Q6_Vqf32_vadd_Vqf32Vsf(q[3], w1));
                const HVX_VectorPair pu = Q6_W_vshuff_VVR(h[1], h[0], -2), pv = Q6_W_vshuff_VVR(h[3], h[2], -2);
                *PK_TILE(q_u, k, r) = Q6_V_lo_W(pu), *PK_TILE(q_u, k + 1, r) = Q6_V_hi_W(pu);
                *PK_TILE(q_v, k, r) = Q6_V_lo_W(pv), *PK_TILE(q_v, k + 1, r) = Q6_V_hi_W(pv);
            }
        }

        pk_outputs(a, desk, tiles + a->k, i, x + n, b + n, 3 * n, have);

        x += 2 * n, b += 2 * n;
        for (uint32_t k = 0; k < e; k++) {
            uint8_t *y = tiles + a->v + ((size_t) (k / 2) * a->rows * 2 + i * 2 + k % 2) * ACT_BYTES;
            for (uint32_t r = 0; r < 32; r += 2) {  // frames past the end must be 0, not what was there
                const HVX_Vector zero = Q6_V_vzero(), *from = x + (size_t) r * 3 * n + k;
                *PK_TILE(y, 0, r) = hf_qf(r < have ? Q6_Vqf32_vadd_VsfVsf(from[0], b[k]) : zero,
                                          r + 1 < have ? Q6_Vqf32_vadd_VsfVsf(from[3 * n], b[k]) : zero);
            }
        }
    }
}

// score = softmax((score + shifted) / sqrt(e)) for 32 queries of one head, two at a time as they lie in a tile.
static __attribute__((noinline)) void hvx_attn_softmax(void *arg, uint32_t tid) {
    PkJob           *c = arg;
    const PkAttn    *a = c->attn;
    const uint32_t   t = a->t, groups = a->rows;
    const HVX_Vector scale = vmul_sf(vrsqrt_sf(splat_sf((float) (a->e * PK_LANES))), splat_sf((float) PK_SCORE_DOWN));
    const HVX_Vector lowest = splat_sf(-3.0e38f);
    const HVX_VectorPred end = Q6_Q_vsetq2_R((int) ((t - (groups - 1) * PK_LANES) * 4));
    HVX_Vector      *s0 = c->desks[tid].share[0], *s1 = c->desks[tid].share[1];
    PK_ROWS(c, unit) {
        const uint32_t head = unit / a->rows, row = unit % a->rows, base = pk_near(a, row) * 64;
        uint8_t       *score = pk_score_at(a, head, row), *shift = pk_shift_at(a, head, row);
        for (uint32_t r = 0; r < 32 && row * 32 + r < t; r += 2) {
            // The distance from query q to frame 0 is q, whose encoding is number t - 1 - q.
            const uint32_t q = row * 32 + r, from0 = t - 1 - q - base, from1 = q + 1 < t ? from0 - 1 : from0;
            const uint32_t n0 = from0 / 32, n1 = from1 / 32;
            const int      by0 = (int) (from0 % 32 * 4), by1 = (int) (from1 % 32 * 4);
            HVX_Vector     a0 = Q6_V_lo_W(qf_hf(*PK_TILE(shift, n0, r))), a1 = Q6_V_hi_W(qf_hf(*PK_TILE(shift, n1, r)));
            HVX_Vector     top0 = lowest, top1 = lowest, sum0 = Q6_V_vzero(), sum1 = Q6_V_vzero();
            for (uint32_t g = 0; g < groups; g++) {
                const HVX_VectorPair k  = qf_hf(*PK_TILE(score, g, r));
                const HVX_Vector     b0 = Q6_V_lo_W(qf_hf(*PK_TILE(shift, n0 + g + 1, r))), b1 = Q6_V_hi_W(qf_hf(*PK_TILE(shift, n1 + g + 1, r)));
                HVX_Vector x0 = vmul_sf(sf_qf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(k), Q6_V_valign_VVR(b0, a0, by0))), scale);
                HVX_Vector x1 = vmul_sf(sf_qf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(k), Q6_V_valign_VVR(b1, a1, by1))), scale);
                if (g + 1 == groups) x0 = Q6_V_vmux_QVV(end, x0, lowest), x1 = Q6_V_vmux_QVV(end, x1, lowest);
                s0[g] = x0, s1[g] = x1, a0 = b0, a1 = b1;
                top0 = Q6_Vsf_vmax_VsfVsf(top0, x0), top1 = Q6_Vsf_vmax_VsfVsf(top1, x1);
            }
            top0 = vtop_sf(top0), top1 = vtop_sf(top1);
            for (uint32_t g = 0; g < groups; g += PK_WIDE / 2) {
                HVX_Vector v[PK_WIDE];
                for (uint32_t i = 0; i < PK_WIDE / 2; i++) v[2 * i] = vsub_sf(s0[PK_AT(g, groups)], top0), v[2 * i + 1] = vsub_sf(s1[PK_AT(g, groups)], top1);
                vexp_sf(v);
                for (uint32_t i = 0; i < PK_WIDE / 2 && g + i < groups; i++) {
                    HVX_Vector x0 = v[2 * i], x1 = v[2 * i + 1];
                    if (g + i + 1 == groups) x0 = Q6_V_vand_QV(end, x0), x1 = Q6_V_vand_QV(end, x1);
                    s0[g + i] = x0, s1[g + i] = x1;
                    sum0 = Q6_Vqf32_vadd_Vqf32Vsf(sum0, x0), sum1 = Q6_Vqf32_vadd_Vqf32Vsf(sum1, x1);
                }
            }
            sum0 = vrecip_sf(vsum_qf32(sum0)), sum1 = vrecip_sf(vsum_qf32(sum1));  // the sums are at least 1
            for (uint32_t g = 0; g < groups; g++) {
                *PK_TILE(score, g, r) = hf_qf(Q6_Vqf32_vmpy_VsfVsf(s0[g], sum0), Q6_Vqf32_vmpy_VsfVsf(s1[g], sum1));
            }
        }
    }
}

// Brings the results for 32 queries of one head to their place in out.
static __attribute__((noinline)) void hvx_attn_store(void *arg, uint32_t tid) {
    PkJob         *c = arg;
    const PkAttn  *a = c->attn;
    const uint32_t n = c->d / PK_LANES;
    (void) tid;
    PK_ROWS(c, unit) {
        const uint32_t head = unit / a->rows, row = unit % a->rows;
        const uint8_t *tiles = pk_out_at(a, head, row);
        for (uint32_t r = 0; r < 32 && row * 32 + r < a->t; r += 2) {
            HVX_Vector *y = PK_VECTORS(c->out, row * 32 + r, c->d) + (c->first + head) * a->e;
            for (uint32_t k = 0; k < a->e; k++) {
                const HVX_VectorPair v = qf_hf(*PK_TILE(tiles, k, r));
                y[k] = sf_qf(Q6_V_lo_W(v));
                if (row * 32 + r + 1 < a->t) y[n + k] = sf_qf(Q6_V_hi_W(v));
            }
        }
    }
}

// On HMX: score and shift of `heads` heads.
static void hmx_attn_scores(const PkAttn *a, uint32_t heads, const uint8_t *bias) {
    const uint32_t block = a->deep * 2 * ACT_BYTES;
    uint8_t       *out = NULL;
    for (uint32_t h = 0; h < heads; h++) {
        const uint32_t tiles = (uint32_t) (a->base + (size_t) h * a->bytes);
        for (uint32_t r = 0; r < a->rows; r++) {
            const uint32_t at = r * a->deep * ACT_BYTES, first = pk_near(a, r);
            out = pk_score_at(a, h, r);
            for (uint32_t b = 0; b < a->keys; b++, out += 2 * ACT_BYTES) {
                hmx_mul_f16(tiles + a->q_u + at, tiles + a->k + b * block, a->deep);
                hmx_store_f16(out, bias, 0);
            }
            out = pk_shift_at(a, h, r);
            for (uint32_t b = first; b < a->dists && b < first + a->near; b++, out += 2 * ACT_BYTES) {
                hmx_mul_f16(tiles + a->q_v + at, tiles + a->p + b * block, a->deep);
                hmx_store_f16(out, bias, 0);
            }
        }
    }
    (void) *(volatile uint8_t *) (out - 1);  // completes the HMX stores
}

// On HMX: out = score v of `heads` heads.
static void hmx_attn_values(const PkAttn *a, uint32_t heads, const uint8_t *bias) {
    uint8_t *out = NULL;
    for (uint32_t h = 0; h < heads; h++) {
        const uint32_t v = (uint32_t) (a->base + (size_t) h * a->bytes + a->v);
        for (uint32_t r = 0; r < a->rows; r++) {
            const uint32_t score = (uint32_t) pk_score_at(a, h, r);
            out = pk_out_at(a, h, r);
            for (uint32_t b = 0; b < a->deep / 2; b++, out += 2 * ACT_BYTES) {
                for (uint32_t i = 0; i < a->rows; i += DEEP) {
                    hmx_mul_f16(score + i * ACT_BYTES, v + (b * a->rows + i) * 2 * ACT_BYTES, a->rows - i < DEEP ? a->rows - i : DEEP);
                }
                hmx_store_f16(out, bias, 0);
            }
        }
    }
    (void) *(volatile uint8_t *) (out - 1);
}

// ---------------------------------------------------------------------------- the call

typedef struct {
    Session      *s;
    uint8_t      *weights;  // w_buf
    const float  *dist;
    uint32_t      t, d, ff, heads;
    float        *x, *h, *wide, *pos, *packed;
    uint8_t      *scratch_base;
    uint64_t      scratch_used;
    uint64_t      hmx_ticks, hvx_ticks;
    PkDesk        desks[THREADS];
    Native        mul __attribute__((aligned(VLEN)));
    ParakeetLayerDesc layer[];
} Pk;

#define PK_TRY(x)              \
    do {                       \
        const int rc_ = (x);   \
        if (rc_) return rc_;   \
    } while (0)

// Runs one kernel over `rows` rows on this thread and three workers: all four HVX units. VTCM is not held meanwhile, and
// HVX is given back at once, since native_mul()'s fourth worker needs it.
static int pk_glue(Pk *p, JobFn fn, uint32_t rows, PkJob job) {
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    job.rows = rows, job.grain = rows / (THREADS * 8) + 1;
    job.t = p->t, job.heads = p->heads;
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) return AEE_EFAILED;
    pool_run(p->s, fn, &job, THREADS - 1);
    qurt_hvx_unlock();
    p->hvx_ticks += HAP_perf_get_qtimer_count() - t0;
    return p->s->stuck ? AEE_EEXPIRED : AEE_SUCCESS;
}

// y[m, n] = x[m, k] * W^T for any m
static int dsp_q8_mul(Pk *p, float *y, uint32_t w_off, const float *x, uint32_t m, uint32_t k, uint32_t n) {
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    Native        *t = &p->mul;
    int            err = AEE_SUCCESS;
    for (uint32_t r = 0; r < m && !err; r += MAX_ROWS) {
        Rsp rsp;
        memset(&rsp, 0, sizeof(rsp));
        memset(t, 0, sizeof(*t));
        t->s = p->s, t->op = OP_HMX_Q8_0, t->m = m - r < MAX_ROWS ? m - r : MAX_ROWS, t->k = k, t->n = n;
        t->x = x + (size_t) r * k, t->y = y + (size_t) r * n, t->w = p->weights + w_off;
        t->unit = 128, t->unit_bytes = 136, t->row_bytes = k / 32 * 34;
        t->padded = up(k, t->unit), t->blocks = (n + COLS - 1) / COLS;
        err = native_mul(p->s, t, &rsp);
    }
    p->hmx_ticks += HAP_perf_get_qtimer_count() - t0;
    return err;
}

#define PK_F32(off) ((const float *) (p->weights + (off)))

// h = norm(x)
static int pk_norm(Pk *p, uint32_t w, uint32_t b) {
    return pk_glue(p, hvx_layernorm, p->t, (PkJob) { .d = p->d, .out = p->h, .in = p->x, .w = PK_F32(w), .b = PK_F32(b) });
}

// x += share (delta + b)
static int pk_leave(Pk *p, const float *delta, uint32_t b, float share) {
    return pk_glue(p, hvx_add_scaled_bias, p->t, (PkJob) { .d = p->d, .add = 1, .share = share, .out = p->x, .in = delta, .b = PK_F32(b) });
}

static int pk_feed(Pk *p, uint32_t norm_w, uint32_t norm_b, uint32_t w1, uint32_t b1, uint32_t w2, uint32_t b2) {
    PK_TRY(pk_norm(p, norm_w, norm_b));
    PK_TRY(dsp_q8_mul(p, p->wide, w1, p->h, p->t, p->d, p->ff));
    PK_TRY(pk_glue(p, hvx_bias_silu, p->t, (PkJob) { .d = p->ff, .out = p->wide, .b = PK_F32(b1) }));
    PK_TRY(dsp_q8_mul(p, p->h, w2, p->wide, p->t, p->ff, p->d));
    return pk_leave(p, p->h, b2, 0.5f);
}

// out = the attention of all heads, from the products in p->wide and p->pos. Holds HVX, then VTCM and HMX, in the order and
// the way of gemm(): this thread drives HMX, and is one of the four HVX threads when HMX has nothing to do.
static int pk_attend(Pk *p, const ParakeetLayerDesc *l, float *out) {
    Session *s = p->s;
    PkAttn   a;
    Probe    probe;
    pk_attn_layout(&a, p->t, p->d / p->heads / PK_LANES);
    memset(&probe, 0, sizeof(probe));
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    uint64_t       hmx = 0;
    const uint32_t vtcm = 4096 + a.bytes <= 4 * MIB ? 4 * MIB : 8 * MIB;
    if (4096 + a.bytes > vtcm) return AEE_ENOMEMORY;
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) return AEE_EFAILED;  // before VTCM, as every session does
    int rc = resources_take(s, vtcm, &probe);
    if (rc) {
        qurt_hvx_unlock();
        return rc;
    }
    uint8_t *bias = s->vtcm;
    a.base = s->vtcm + 4096;
    bias_table(bias, half_inverse(PK_SCORE_DOWN));
    bias_table(bias + 256, half_inverse(1));
    const uint32_t fit = (s->ctx_bytes - 4096) / a.bytes;
    s->stuck = 0;
    for (uint32_t first = 0; first < p->heads && !s->stuck; first += fit) {
        const uint32_t heads = p->heads - first < fit ? p->heads - first : fit;
        PkJob job = { .grain = 1, .t = p->t, .d = p->d, .heads = heads, .first = first, .attn = &a, .desks = p->desks, .out = out, .wide = p->wide,
                      .in = p->pos, .b = PK_F32(l->qkv_b), .u = PK_F32(l->pos_u), .v = PK_F32(l->pos_v) };
        job.rows = heads * (a.rows + (2 * a.t - 1 + 31) / 32);
        pool_run(s, hvx_attn_tiles, &job, THREADS - 1);
        if (s->stuck) break;
        uint64_t t1 = HAP_perf_get_qtimer_count();
        hmx_attn_scores(&a, heads, bias);
        hmx += HAP_perf_get_qtimer_count() - t1;
        job.next = 0, job.rows = heads * a.rows;
        pool_run(s, hvx_attn_softmax, &job, THREADS - 1);
        if (s->stuck) break;
        t1 = HAP_perf_get_qtimer_count();
        hmx_attn_values(&a, heads, bias + 256);
        hmx += HAP_perf_get_qtimer_count() - t1;
        job.next = 0;
        pool_run(s, hvx_attn_store, &job, THREADS - 1);
    }
    resources_give(s, &probe);
    qurt_hvx_unlock();
    p->hmx_ticks += hmx;
    p->hvx_ticks += HAP_perf_get_qtimer_count() - t0 - hmx;
    if (s->stuck) return AEE_EEXPIRED;
    return probe.rc_hmx_unlock ? probe.rc_hmx_unlock : probe.rc_release;
}

static int pk_attention(Pk *p, const ParakeetLayerDesc *l) {
    const uint32_t t = p->t, d = p->d;
    PK_TRY(pk_norm(p, l->norm_attn_w, l->norm_attn_b));
    PK_TRY(dsp_q8_mul(p, p->wide, l->qkv_w, p->h, t, d, 3 * d));
    PK_TRY(dsp_q8_mul(p, p->pos, l->pos_w, p->dist, 2 * t - 1, d, d));
    PK_TRY(pk_attend(p, l, p->h));
    PK_TRY(dsp_q8_mul(p, p->wide, l->out_w, p->h, t, d, d));
    return pk_leave(p, p->wide, l->out_b, 1.0f);
}

static int pk_convolution(Pk *p, const ParakeetLayerDesc *l) {
    const uint32_t t = p->t, d = p->d;
    float         *mixed = p->packed;
    PK_TRY(pk_norm(p, l->norm_conv_w, l->norm_conv_b));
    PK_TRY(dsp_q8_mul(p, p->wide, l->pw1_w, p->h, t, d, 2 * d));
    PK_TRY(pk_glue(p, hvx_bias_glu, t, (PkJob) { .d = d, .out = mixed, .wide = p->wide, .b = PK_F32(l->pw1_b) }));
    PK_TRY(pk_glue(p, hvx_dwconv9_silu, t, (PkJob) { .d = d, .out = p->h, .in = mixed, .w = PK_F32(l->dw_taps), .b = PK_F32(l->dw_shift) }));
    PK_TRY(dsp_q8_mul(p, p->wide, l->pw2_w, p->h, t, d, d));
    return pk_leave(p, p->wide, l->pw2_b, 1.0f);
}

// Finds a Q8_0 matrix, and syncs it if the CPU may have written it.
static int pk_matrix(const Session *s, const ParakeetReq *q, uint32_t off, uint32_t rows, uint32_t cols) {
    const uint64_t bytes = (uint64_t) rows * (cols / 32 * 34);
    const uint8_t *w = resolve(s, (Ref) { q->w_buf, off }, bytes, 1);
    if (!w) return AEE_EBADPARM;
    return q->flags & F_W_CLEAN ? AEE_SUCCESS : cache_sync(w, bytes);
}

// Checks n fp32. They must lie in the block that is synced, if it is.
static int pk_floats(const Session *s, const ParakeetReq *q, uint32_t off, uint64_t n) {
    if (!resolve(s, (Ref) { q->w_buf, off }, n * 4, VLEN)) return AEE_EBADPARM;
    if (q->flags & F_W_CLEAN) return AEE_SUCCESS;
    return off >= q->w_f32_off && off - q->w_f32_off + n * 4 <= q->w_f32_bytes ? AEE_SUCCESS : AEE_EBADPARM;
}

static int pk_check_layer(const Session *s, const ParakeetReq *q, const ParakeetLayerDesc *l) {
    const uint32_t d = q->d_model, ff = q->d_ff;
    const struct { uint32_t off, rows, cols; } w[] = {
        { l->ff1_w1, ff, d }, { l->ff1_w2, d, ff }, { l->qkv_w, 3 * d, d }, { l->out_w, d, d }, { l->pos_w, d, d },
        { l->pw1_w, 2 * d, d }, { l->pw2_w, d, d }, { l->ff2_w1, ff, d }, { l->ff2_w2, d, ff },
    };
    const struct { uint32_t off, n; } f[] = {
        { l->norm_ff1_w, d }, { l->norm_ff1_b, d }, { l->ff1_b1, ff }, { l->ff1_b2, d },
        { l->norm_attn_w, d }, { l->norm_attn_b, d }, { l->qkv_b, 3 * d }, { l->out_b, d }, { l->pos_u, d }, { l->pos_v, d },
        { l->norm_conv_w, d }, { l->norm_conv_b, d }, { l->pw1_b, 2 * d }, { l->dw_taps, PK_TAPS * d }, { l->dw_shift, d }, { l->pw2_b, d },
        { l->norm_ff2_w, d }, { l->norm_ff2_b, d }, { l->ff2_b1, ff }, { l->ff2_b2, d }, { l->norm_out_w, d }, { l->norm_out_b, d },
    };
    for (uint32_t i = 0; i < sizeof(f) / sizeof(f[0]); i++) PK_TRY(pk_floats(s, q, f[i].off, f[i].n));
    for (uint32_t i = 0; i < sizeof(w) / sizeof(w[0]); i++) PK_TRY(pk_matrix(s, q, w[i].off, w[i].rows, w[i].cols));
    return AEE_SUCCESS;
}

static int pk_size_ok(uint32_t x) { return x && x % 32 == 0 && x <= MAX_K; }

// Checks everything and syncs the inputs. *made is freed by the caller, also after an error.
static int pk_prepare(Session *s, const ParakeetReq *q, Pk **made, const float **in, float **out, uint64_t *out_bytes) {
    const uint64_t t = q->t, d = q->d_model;
    const int      pre = q->pre_w_off != PK_NONE, joint = q->joint_enc_w_off != PK_NONE;
    if (q->flags & ~(F_A_CLEAN | F_W_CLEAN) || !t || t > MAX_ROWS || !q->n_layers || q->n_layers > PK_MAX_LAYERS) return AEE_EBADPARM;
    if (!pk_size_ok(q->d_model) || !pk_size_ok(q->d_ff) || !q->n_heads || d % q->n_heads || d / q->n_heads % PK_LANES) return AEE_EBADPARM;
    if (d / q->n_heads > PK_HEAD_VECS * PK_LANES) return AEE_EUNSUPPORTED;
    if ((pre && !pk_size_ok(q->sub_width)) || (joint && !pk_size_ok(q->joint_hidden)) || q->w_buf == q->io_buf) return AEE_EBADPARM;

    const uint64_t widest = q->d_ff > 3 * d ? q->d_ff : 3 * d;
    const uint64_t desc_bytes = (uint64_t) q->n_layers * sizeof(ParakeetLayerDesc);
    const struct { uint32_t off; uint64_t bytes; } part[] = {
        { q->desc_off, desc_bytes },
        { q->in_off, t * (pre ? q->sub_width : d) * 4 },
        { q->dist_off, (2 * t - 1) * d * 4 },
        { q->out_off, t * (joint ? q->joint_hidden : d) * 4 },
        { q->scratch_off, 4 * (d * (8 * t - 2) + t * widest) },
    };
    uint8_t *at[5];
    if (q->scratch_bytes < part[4].bytes) return AEE_EBADPARM;
    for (uint32_t i = 0; i < 5; i++) {
        if (!(at[i] = resolve(s, (Ref) { q->io_buf, part[i].off }, part[i].bytes, VLEN))) return AEE_EBADPARM;
        // out and scratch, the last two, are written
        for (uint32_t j = 0; i >= 3 && j < i; j++) if (overlaps(at[i], part[i].bytes, at[j], part[j].bytes)) return AEE_EBADPARM;
    }

    PK_TRY(cache_sync(at[0], desc_bytes));
    Pk *p = *made = memalign(VLEN, sizeof(*p) + desc_bytes);
    if (!p) return AEE_ENOMEMORY;
    memset(p, 0, sizeof(*p));
    memcpy(p->layer, at[0], desc_bytes);  // so that the host cannot change it after the checks

    if (!(q->flags & F_W_CLEAN)) {
        const uint8_t *block = resolve(s, (Ref) { q->w_buf, q->w_f32_off }, q->w_f32_bytes, VLEN);
        if (!block) return AEE_EBADPARM;
        PK_TRY(cache_sync(block, q->w_f32_bytes));
    }
    if (pre) {
        PK_TRY(pk_floats(s, q, q->pre_b_off, d));
        PK_TRY(pk_matrix(s, q, q->pre_w_off, q->d_model, q->sub_width));
    }
    if (joint) {
        PK_TRY(pk_floats(s, q, q->joint_enc_b_off, q->joint_hidden));
        PK_TRY(pk_matrix(s, q, q->joint_enc_w_off, q->joint_hidden, q->d_model));
    }
    for (uint32_t l = 0; l < q->n_layers; l++) PK_TRY(pk_check_layer(s, q, &p->layer[l]));
    if (!(q->flags & F_A_CLEAN)) {
        PK_TRY(cache_sync(at[1], part[1].bytes));
        PK_TRY(cache_sync(at[2], part[2].bytes));
    }

    p->s = s, p->weights = resolve(s, (Ref) { q->w_buf, 0 }, 0, 1), p->dist = (const float *) at[2];
    p->t = q->t, p->d = q->d_model, p->ff = q->d_ff, p->heads = q->n_heads;
    p->scratch_base = at[4], p->scratch_used = part[4].bytes;
    p->x      = (float *) at[4];
    p->h      = p->x + t * d;
    p->wide   = p->h + t * d;
    p->pos    = p->wide + t * widest;
    p->packed = p->pos + (2 * t - 1) * d;
    *in = (const float *) at[1], *out = (float *) at[3], *out_bytes = part[3].bytes;
    return AEE_SUCCESS;
}

static int pk_encode(Pk *p, const ParakeetReq *q, const float *in, float *out, ParakeetRsp *rsp) {
    const uint32_t t = p->t, d = p->d;
    const int      joint = q->joint_enc_w_off != PK_NONE;
    if (q->pre_w_off != PK_NONE) {
        PK_TRY(dsp_q8_mul(p, p->h, q->pre_w_off, in, t, q->sub_width, d));
        PK_TRY(pk_glue(p, hvx_add_scaled_bias, t, (PkJob) { .d = d, .share = q->xscale, .out = p->x, .in = p->h, .b = PK_F32(q->pre_b_off) }));
    } else {
        memcpy(p->x, in, (size_t) t * d * 4);
    }
    for (uint32_t i = 0; i < q->n_layers; i++) {
        const ParakeetLayerDesc *l = &p->layer[i];
        PK_TRY(pk_feed(p, l->norm_ff1_w, l->norm_ff1_b, l->ff1_w1, l->ff1_b1, l->ff1_w2, l->ff1_b2));
        const uint64_t t0 = HAP_perf_get_time_us();
        PK_TRY(pk_attention(p, l));
        const uint64_t t1 = HAP_perf_get_time_us();
        PK_TRY(pk_convolution(p, l));
        rsp->attn_us += t1 - t0, rsp->conv_us += HAP_perf_get_time_us() - t1;
        PK_TRY(pk_feed(p, l->norm_ff2_w, l->norm_ff2_b, l->ff2_w1, l->ff2_b1, l->ff2_w2, l->ff2_b2));
        float *h = p->h;
        if (!joint && i + 1 == q->n_layers) p->h = out;
        PK_TRY(pk_norm(p, l->norm_out_w, l->norm_out_b));
        p->h = p->x, p->x = h;
        rsp->layers_done = i + 1;
    }
    if (!joint) return AEE_SUCCESS;
    PK_TRY(dsp_q8_mul(p, out, q->joint_enc_w_off, p->x, t, d, q->joint_hidden));
    return pk_glue(p, hvx_add_bias, t, (PkJob) { .d = q->joint_hidden, .out = out, .b = PK_F32(q->joint_enc_b_off) });
}

static int do_parakeet(Session *s, remote_arg *pra) {
    ParakeetReq  q;
    ParakeetRsp  r;
    Pk          *p = NULL;
    const float *in;
    float       *out;
    uint64_t     out_bytes;
    if (pra[0].buf.nLen < sizeof(q) || pra[1].buf.nLen < sizeof(r)) return AEE_EBADPARM;
    memcpy(&q, pra[0].buf.pv, sizeof(q));
    memset(&r, 0, sizeof(r));
    qurt_mutex_lock(&s->lock);
    const uint64_t t0 = HAP_perf_get_time_us();
    r.status = pk_prepare(s, &q, &p, &in, &out, &out_bytes);
    if (!r.status) r.status = pk_encode(p, &q, in, out, &r);
    if (!r.status) r.status = cache_sync(out, out_bytes);
    if (p && p->scratch_base) (void) cache_sync(p->scratch_base, p->scratch_used);
    if (p) r.hmx_us = HAP_perf_qtimer_count_to_us(p->hmx_ticks), r.hvx_us = HAP_perf_qtimer_count_to_us(p->hvx_ticks);
    free(p);
    r.total_us = HAP_perf_get_time_us() - t0;
    qurt_mutex_unlock(&s->lock);
    memcpy(pra[1].buf.pv, &r, sizeof(r));
    return AEE_SUCCESS;
}

#undef PK_F32
#undef PK_TRY
#undef PK_TILE
#undef PK_AT
#undef PK_EACH
#undef PK_CONST
#undef PK_VECTORS
#undef PK_ROWS
