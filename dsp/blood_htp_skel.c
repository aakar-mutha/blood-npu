// blood_htp_skel.c - clean-room FastRPC skel for the Hexagon v73 cDSP.
//
// One exported symbol: blood_htp_skel_handle_invoke(). No QAIC-generated code and no
// QNN / GenieX / ggml dependency; only the Hexagon SDK headers and the DSP's own runtime.
// The byte-level wire contract is documented in ABI.md. Keep the two in sync.
//
// HVX notes:
//  * v73 HVX documents float arithmetic as qf32 ("qfloat") only, so kernels take IEEE inputs,
//    accumulate in qf32 and convert back to IEEE before storing. qf32 has no Inf/NaN.
//  * Inputs may have any element-aligned address. The hot kernels have a faster aligned variant.
//    Row tails go through load_tail(), which never touches a page the row does not touch.
//
// Threading: each session owns up to three workers. Together with the FastRPC thread that fills
// the four HVX contexts. Workers sleep on a futex between calls. Inside a call they spin briefly
// for the next job before they sleep.

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "hexagon_protos.h"
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "qurt_futex.h"
#include "qurt_hvx.h"
#include "qurt_memory.h"
#include "qurt_mutex.h"
#include "qurt_thread.h"
#include "remote.h"

#if __HVX_ARCH__ != 73 || __HVX_LENGTH__ != 128
#error "build with -mv73 -mhvx -mhvx-length=128B"
#endif

// ---------------------------------------------------------------------------- wire ABI

enum { M_OPEN, M_CLOSE, M_HWINFO, M_EXEC_OP, M_MAP_BUF, M_UNMAP_BUF, M_EXEC_BATCH };
enum { OP_PING, OP_VEC_ADD_F32, OP_MATMUL_F32, OP_GEMV_Q8_0, OP_RMSNORM_F32, OP_GEMV_Q4_0,
       OP_TERN_PULI_GEMV };

#define BLOOD_MAGIC      0x424C4431u  // "BLD1"
#define BLOOD_REF_MAPPED 0x80000000u  // BloodRef.buf: map_buf id (set) or inline index (clear)

// BloodOpReq.flags: skip DSP cache maintenance for one mapped operand. No effect on inline ones.
#define BLOOD_F_A_CLEAN      1u
#define BLOOD_F_B_CLEAN      2u
#define BLOOD_F_OUT_NOFLUSH  4u
#define BLOOD_F_ALL          7u

typedef struct {
    uint32_t magic, arch, n_hvx, n_hmx;
    uint64_t vtcm_size_bytes;
    uint64_t reserved;  // DSP time in us at the query
} BloodHwInfo;

typedef struct {
    uint32_t buf;
    uint32_t off;  // bytes
} BloodRef;

typedef struct {
    uint32_t op, flags;
    uint32_t m, n, k;
    float    eps;
    uint32_t val;
    uint32_t reserved0;
    BloodRef a, b, out;
    uint32_t reserved1[2];
} BloodOpReq;

typedef struct {
    int32_t  status;  // AEE_* result of the op
    uint32_t val;     // OP_PING: request val + 1
    uint64_t dsp_time_us;
    uint64_t elapsed_us;
    uint64_t elapsed_pcycles;
} BloodOpRsp;

typedef struct {
    int32_t  status;         // of the first op that failed, else 0
    uint32_t ops_completed;  // also the index of the op that failed
    uint64_t total_dsp_us;
    uint64_t total_pcycles;
} BloodBatchRsp;

typedef struct {
    int32_t  fd;
    uint32_t size;
} BloodMapReq;

typedef struct {
    uint32_t buf_id;  // 0 on failure
    int32_t  status;
} BloodMapRsp;

typedef struct {
    uint32_t buf_id;
    uint32_t reserved;
} BloodUnmapReq;

typedef struct {
    int32_t  status;
    uint32_t reserved;
} BloodUnmapRsp;

_Static_assert(sizeof(BloodHwInfo) == 32, "abi");
_Static_assert(sizeof(BloodOpReq) == 64 && offsetof(BloodOpReq, a) == 32, "abi");
_Static_assert(sizeof(BloodOpRsp) == 32, "abi");
_Static_assert(sizeof(BloodBatchRsp) == 24, "abi");
_Static_assert(sizeof(BloodMapReq) == 8 && sizeof(BloodMapRsp) == 8, "abi");
_Static_assert(sizeof(BloodUnmapReq) == 8 && sizeof(BloodUnmapRsp) == 8, "abi");

// ---------------------------------------------------------------------------- session

#define VLEN 128u
#define VF   32u  // f32 lanes per vector

#define MAX_MAPS 64
#define MAX_DIM  (1u << 28)  // keeps every m * n * element-size product inside uint64_t

#define MAX_THREADS  4u  // including the calling FastRPC thread
#define WORKER_STACK 16384u

#define VTCM_BYTES      (2048u * 1024)
#define VTCM_TIMEOUT_US 1000u  // then use the heap

typedef void (*JobFn)(void *arg);

typedef struct {
    unsigned int state __attribute__((aligned(VLEN)));  // futex word, see "worker pool"
    unsigned int sleepers;                              // threads in, or about to enter, a futex wait on state
    JobFn        fn;
    void        *arg;

    uint32_t      n_workers;
    qurt_thread_t tid[MAX_THREADS - 1];
    void         *stack[MAX_THREADS - 1];
} Pool;

// Per-vector controls that spread a quantized row's fp16 block scales over its int32 lanes.
// They repeat every Q*_PERIOD vectors. See "quantized GEMV" below.
#define Q8_PERIOD 17u
#define Q4_PERIOD 9u

typedef struct {
    HVX_Vector cur, prev, lead;
} LaneCtl;

typedef struct {
    Pool    pool;
    LaneCtl q8_ctl[Q8_PERIOD], q4_ctl[Q4_PERIOD];

    unsigned int vtcm_ctx;  // cached compute-resource context, 0 if VTCM was not available
    uint8_t     *vtcm;
    int          vtcm_held;

    qurt_mutex_t lock;  // FastRPC may run calls on one handle concurrently
    struct {
        uint8_t *va;
        uint32_t size;
    } map[MAX_MAPS];
} Session;

// ---------------------------------------------------------------------------- worker pool

//
// QuRT runs threads of equal priority without time slices, and lets more threads hold HVX than there
// are contexts. When other sessions or processes are busy too, threads that only spin can therefore
// keep the ones they wait for off the processor forever. So every wait spins only briefly, for low
// latency, and then sleeps.

#define LOAD(p)     __atomic_load_n(p, __ATOMIC_ACQUIRE)
#define ADD(p, v)   __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL)
#define CAS(p, old, v) __atomic_compare_exchange_n(p, old, v, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)

#define SPINS 2000u  // tens of microseconds

// Spins until *p is no longer old. Returns 0 if that takes too long.
static int spin_while(const unsigned int *p, unsigned int old) {
    for (uint32_t i = 0; i < SPINS; i++) {
        if (LOAD(p) != old) return 1;
        __asm__ volatile("pause(#8)");
    }
    return 0;
}

// Pool.state: workers inside the current job in the low bits, then these flags, then the job number.
#define POOL_INSIDE 0x0fu
#define POOL_OPEN   0x10u  // the job can be joined
#define POOL_ACTIVE 0x20u  // more jobs are likely soon: stay awake, holding HVX
#define POOL_QUIT   0x40u
#define POOL_JOB    0x80u

// Adds to state and wakes whoever sleeps on it.
static void pool_add(Pool *p, unsigned int delta) {
    __atomic_fetch_add(&p->state, delta, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);  // pairs with pool_sleep(): one side sees the other
    if (LOAD(&p->sleepers)) qurt_futex_wake(&p->state, (int) MAX_THREADS);
}

// Sleeps until state is no longer old. May return early.
static void pool_sleep(Pool *p, unsigned int old) {
    __atomic_fetch_add(&p->sleepers, 1, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    qurt_futex_wait(&p->state, (int) old);
    ADD(&p->sleepers, -1u);
}

static void worker_main(void *arg) {
    Pool        *p      = arg;
    unsigned int last   = 0;  // the last job joined
    int          locked = 0;
    for (;;) {
        unsigned int s = LOAD(&p->state);
        if (!(s & POOL_ACTIVE)) {
            if (locked) qurt_hvx_unlock();
            locked = 0;
            if (s & POOL_QUIT) qurt_thread_exit(0);
            pool_sleep(p, s);
        } else if (!locked) {
            // A worker without HVX is of no use, but nobody waits for one that has not joined a job.
            if (!(locked = qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK)) pool_sleep(p, s);
        } else if ((s & POOL_OPEN) && s / POOL_JOB != last) {
            if (!CAS(&p->state, &s, s + 1)) continue;
            last = s / POOL_JOB;
            p->fn(p->arg);
            pool_add(p, -1u);
        } else if (!spin_while(&p->state, s)) {
            pool_sleep(p, s);
        }
    }
}

// Creates as many workers as it can. Zero is fine: the caller then does all the work.
static void pool_start(Pool *p) {
    uint32_t units = ((uint32_t) qurt_hvx_get_units() >> 8) & 0xff;
    uint32_t want  = units < MAX_THREADS ? units : MAX_THREADS;
    int      prio  = qurt_thread_get_priority(qurt_thread_get_id());
    while (p->n_workers + 1 < want) {
        uint32_t           i = p->n_workers;
        qurt_thread_attr_t attr;
        if (!(p->stack[i] = memalign(VLEN, WORKER_STACK))) return;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "blood-hvx");
        qurt_thread_attr_set_stack_addr(&attr, p->stack[i]);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK);
        qurt_thread_attr_set_priority(&attr, (unsigned short) prio);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        if (qurt_thread_create(&p->tid[i], &attr, worker_main, p) != QURT_EOK) {
            free(p->stack[i]);
            return;
        }
        p->n_workers++;
    }
}

static void pool_stop(Pool *p) {
    int status;
    pool_add(p, POOL_QUIT);
    for (uint32_t i = 0; i < p->n_workers; i++) {
        qurt_thread_join(p->tid[i], &status);
        free(p->stack[i]);
    }
}

// Wakes the workers. Call it as early as possible: waking takes longer than handing out a job.
static void pool_begin(Pool *p) {
    if (p->n_workers && !(LOAD(&p->state) & POOL_ACTIVE)) pool_add(p, POOL_ACTIVE);
}

static void pool_end(Pool *p) {
    if (LOAD(&p->state) & POOL_ACTIVE) pool_add(p, -POOL_ACTIVE);
}

// Runs fn(arg) on the caller and, at most once each, on the workers that are ready in time. fn
// splits the work itself, by claiming tiles from an atomic counter in arg, and must return only
// when none are left to claim.
static void pool_run(Pool *p, JobFn fn, void *arg) {
    if (!(LOAD(&p->state) & POOL_ACTIVE)) {
        fn(arg);
        return;
    }
    p->fn  = fn;
    p->arg = arg;
    pool_add(p, POOL_JOB + POOL_OPEN);
    fn(arg);
    ADD(&p->state, -POOL_OPEN);  // nobody needs to wake for this
    for (unsigned int s; (s = LOAD(&p->state)) & POOL_INSIDE;) {
        if (!spin_while(&p->state, s)) pool_sleep(p, s);
    }
}

// ---------------------------------------------------------------------------- power and VTCM

// Votes for maximum core and bus clocks until power_release(). Best effort: compute works without.
static void power_vote(void *client) {
    HAP_power_request_t r;
    memset(&r, 0, sizeof(r));
    r.type    = HAP_power_set_apptype;
    r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set(client, &r);

    memset(&r, 0, sizeof(r));
    r.type                          = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable       = TRUE;
    r.dcvs_v3.dcvs_enable           = FALSE;
    r.dcvs_v3.dcvs_option           = HAP_DCVS_V2_PERFORMANCE_MODE;
    r.dcvs_v3.set_latency           = TRUE;
    r.dcvs_v3.latency               = 40;
    r.dcvs_v3.set_core_params       = TRUE;
    r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_bus_params            = TRUE;
    r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    HAP_power_set(client, &r);

    memset(&r, 0, sizeof(r));
    r.type         = HAP_power_set_HVX;
    r.hvx.power_up = TRUE;
    HAP_power_set(client, &r);
}

static void power_release(void *client) {
    HAP_power_request_t r;
    memset(&r, 0, sizeof(r));
    r.type         = HAP_power_set_HVX;
    r.hvx.power_up = FALSE;
    HAP_power_set(client, &r);
    HAP_power_set_dcvs_v3_init(&r);  // removes the clock votes even if destroy is unsupported
    HAP_power_set(client, &r);
    HAP_power_destroy(client);
}

// Returns VTCM_BYTES of VTCM, held until vtcm_release(), or NULL if another client has it.
static uint8_t *vtcm_acquire(Session *s) {
    if (s->vtcm_held) return s->vtcm;
    if (!s->vtcm_ctx) {
        compute_res_attr_t attr;
        void              *va   = NULL;
        unsigned int       size = 0;
        if (HAP_compute_res_attr_init(&attr) || HAP_compute_res_attr_set_cache_mode(&attr, 1) ||
            HAP_compute_res_attr_set_vtcm_param_v2(&attr, VTCM_BYTES, 0, VTCM_BYTES)) return NULL;
        unsigned int ctx = HAP_compute_res_acquire(&attr, VTCM_TIMEOUT_US);
        if (!ctx) return NULL;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &va, &size) || !va || size < VTCM_BYTES) {
            HAP_compute_res_release(ctx);
            return NULL;
        }
        s->vtcm_ctx = ctx;
        s->vtcm     = va;
    }
    if (HAP_compute_res_acquire_cached(s->vtcm_ctx, VTCM_TIMEOUT_US)) return NULL;
    s->vtcm_held = 1;
    return s->vtcm;
}

static void vtcm_release(Session *s) {
    if (s->vtcm_held) HAP_compute_res_release_cached(s->vtcm_ctx);
    s->vtcm_held = 0;
}

// ---------------------------------------------------------------------------- HVX helpers

static inline HVX_Vector loadu(const void *p) { return *(const HVX_UVector *) p; }
static inline HVX_Vector loada(const void *p) { return *(const HVX_Vector *) p; }
static inline void       storeu(void *p, HVX_Vector v) { *(HVX_UVector *) p = v; }

// Loads n bytes (0 < n < 128) and zeroes the other lanes.
static inline HVX_Vector load_tail(const void *p, uint32_t n) {
    const uint8_t *b  = p;
    HVX_Vector     lo = *(const HVX_Vector *) ((uintptr_t) b & ~127u);
    HVX_Vector     hi = *(const HVX_Vector *) ((uintptr_t) (b + n - 1) & ~127u);
    return Q6_V_vand_QV(Q6_Q_vsetq_R(n), Q6_V_valign_VVR(hi, lo, (uintptr_t) b));
}

static inline void store_tail(void *p, HVX_Vector v, uint32_t n) {
    HVX_Vector tmp = v;
    memcpy(p, &tmp, n);
}

static inline HVX_Vector splat_f32(float x) {
    int32_t bits;
    memcpy(&bits, &x, 4);
    return Q6_V_vsplat_R(bits);
}

static inline float lane0_f32(HVX_Vector v) {
    union { HVX_Vector v; float f[VF]; } u = { .v = v };
    return u.f[0];
}

static inline float hsum_qf32(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) {
        v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_vror_VR(v, s));
    }
    return lane0_f32(Q6_Vsf_equals_Vqf32(v));
}

// Lanes 0..3 of the IEEE result are the sums of a, b, c, d.
static inline HVX_Vector hsum4_qf32(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d) {
    HVX_VectorPair ab   = Q6_W_vshuff_VVR(b, a, -4);
    HVX_VectorPair cd   = Q6_W_vshuff_VVR(d, c, -4);
    HVX_Vector     sab  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(ab), Q6_V_hi_W(ab));
    HVX_Vector     scd  = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(cd), Q6_V_hi_W(cd));
    HVX_VectorPair abcd = Q6_W_vshuff_VVR(scd, sab, -8);
    HVX_Vector     s    = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(abcd), Q6_V_hi_W(abcd));
    for (int r = 64; r >= 16; r >>= 1) {
        s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, r));
    }
    return Q6_Vsf_equals_Vqf32(s);
}

static inline HVX_Vector mac_qf32(HVX_Vector acc, HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(a, b));
}

// Best-effort L2 prefetch of up to 32 KB. p must be mapped: l2fetch faults like a load on its
// start address, and silently stops at the end of the page.
static inline void prefetch(const void *p, uint64_t bytes) {
    uint64_t lines = (bytes + VLEN - 1) / VLEN;
    if (lines > 255) lines = 255;
    if (lines) Q6_l2fetch_AR((void *) p, (128 << 16) | (128 << 8) | (int) lines);
}

// ---------------------------------------------------------------------------- user DMA
//
// Every hardware thread has its own DMA engine, driven by the dm* instructions. Reading DDR into
// VTCM with it, past the L2, is about twice as fast as the best that loads and l2fetch reach.

typedef struct {
    uint32_t next;
    uint32_t ctl;  // [23:0] length, [25:24] type (0 = linear), 29 source bypasses L2, 30 in order, 31 done
    uint32_t src, dst;
} __attribute__((aligned(32))) DmaDesc;

#define DMA_CTL       (1u << 29 | 1u << 30)
#define DMA_RUNNING   1u  // engine status in bits 1:0: 0 idle, 1 running, 2 error

// Queues a copy on this thread's engine. *tail is the last descriptor queued, or NULL.
static void dma_push(DmaDesc **tail, DmaDesc *d, void *dst, const void *src, uint32_t bytes) {
    *d = (DmaDesc) { .ctl = DMA_CTL | bytes, .src = (uint32_t) src, .dst = (uint32_t) dst };
    __asm__ volatile("" ::: "memory");  // the engine reads *d, which the compiler cannot see
    if (*tail) Q6_dmlink_AA(*tail, d);
    else Q6_dmstart_A(d);
    *tail = d;
}

// Returns 0 if the engine stopped without finishing d. Data is then missing, so the caller must
// read the source itself.
static int dma_wait(const DmaDesc *d) {
    const volatile uint32_t *ctl = &d->ctl;
    while (!(*ctl >> 31)) {
        if ((Q6_R_dmpoll() & 3) != DMA_RUNNING) return *ctl >> 31;
    }
    return 1;
}

// Call before the descriptors and buffers of this thread's copies go away. ok: no dma_wait() failed.
static void dma_finish(int ok) {
    if (ok) (void) Q6_R_dmwait();
    else __asm__ volatile("r0 = dmpause" ::: "r0", "memory");
}

// ---------------------------------------------------------------------------- kernels

static void vec_add_f32(float *out, const float *a, const float *b, uint32_t n) {
    uint32_t i = 0;
    for (; i + VF <= n; i += VF) {
        storeu(out + i, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(loadu(a + i), loadu(b + i))));
    }
    if (i < n) {
        uint32_t   t = (n - i) * 4;
        HVX_Vector v = Q6_Vqf32_vadd_VsfVsf(load_tail(a + i, t), load_tail(b + i, t));
        store_tail(out + i, Q6_Vsf_equals_Vqf32(v), t);
    }
}

#define INLINE static inline __attribute__((always_inline))

// out[i * n + j] = dot(a + i * k, b + j * k) for i < rows (1 or 2) and j < 4. Two A rows share the
// loads of four B rows. aligned: all rows are vector aligned. An unaligned load instruction costs
// two L2 accesses even at an aligned address, and L2 bandwidth is what limits this loop.
INLINE void dot4_f32(float *out, uint32_t n, const float *a, const float *b, uint32_t k, const int rows,
                     const int aligned) {
    const float *a1 = a + k, *b0 = b, *b1 = b0 + k, *b2 = b1 + k, *b3 = b2 + k;
    HVX_Vector   s0 = Q6_V_vzero(), s1 = s0, s2 = s0, s3 = s0, t0 = s0, t1 = s0, t2 = s0, t3 = s0;
    uint32_t     i  = 0;
#define DOT4_STEP(LOAD)                                                                   \
    do {                                                                                  \
        HVX_Vector va = LOAD(a + i), v0 = LOAD(b0 + i), v1 = LOAD(b1 + i), v2 = LOAD(b2 + i), v3 = LOAD(b3 + i); \
        s0 = mac_qf32(s0, va, v0), s1 = mac_qf32(s1, va, v1);                             \
        s2 = mac_qf32(s2, va, v2), s3 = mac_qf32(s3, va, v3);                             \
        if (rows == 2) {                                                                  \
            va = LOAD(a1 + i);                                                            \
            t0 = mac_qf32(t0, va, v0), t1 = mac_qf32(t1, va, v1);                         \
            t2 = mac_qf32(t2, va, v2), t3 = mac_qf32(t3, va, v3);                         \
        }                                                                                 \
    } while (0)
    if (aligned) {
        for (; i + VF <= k; i += VF) DOT4_STEP(loada);
    } else {
        for (; i + VF <= k; i += VF) DOT4_STEP(loadu);
    }
    if (i < k) {
        const uint32_t t = (k - i) * 4;
#define LOAD_TAIL(p) load_tail(p, t)
        DOT4_STEP(LOAD_TAIL);
#undef LOAD_TAIL
    }
#undef DOT4_STEP
    store_tail(out, hsum4_qf32(s0, s1, s2, s3), 16);
    if (rows == 2) store_tail(out + n, hsum4_qf32(t0, t1, t2, t3), 16);
}

static float dot_f32(const float *a, const float *b, uint32_t k) {
    HVX_Vector s = Q6_V_vzero();
    uint32_t   i = 0;
    for (; i + VF <= k; i += VF) s = mac_qf32(s, loadu(a + i), loadu(b + i));
    if (i < k) {
        uint32_t t = (k - i) * 4;
        s = mac_qf32(s, load_tail(a + i, t), load_tail(b + i, t));
    }
    return hsum_qf32(s);
}

// C[m, n] = A[m, k] * B[n, k]^T, all row-major and dense. Threads claim ti x tj tiles of C.
typedef struct {
    float       *c;
    const float *a, *b;
    uint32_t     m, n, k, ti, tj, cols, tiles;
    int          aligned;
    unsigned int next;
} MatmulJob;

static void matmul_prefetch(const MatmulJob *w, uint32_t t) {
    if (t >= w->tiles) return;
    uint32_t j = t % w->cols * w->tj, nj = w->n - j < w->tj ? w->n - j : w->tj;
    prefetch(w->b + (size_t) j * w->k, (uint64_t) nj * w->k * 4);
}

INLINE void matmul_rows(const MatmulJob *w, uint32_t i, const int rows, uint32_t j, uint32_t j1,
                        const int aligned) {
    const float *a = w->a + (size_t) i * w->k;
    float       *c = w->c + (size_t) i * w->n;
    for (; j + 4 <= j1; j += 4) dot4_f32(c + j, w->n, a, w->b + (size_t) j * w->k, w->k, rows, aligned);
    for (; j < j1; j++) {
        for (int r = 0; r < rows; r++) c[r * (size_t) w->n + j] = dot_f32(a + r * (size_t) w->k, w->b + (size_t) j * w->k, w->k);
    }
}

static void matmul_worker(void *arg) {
    MatmulJob *w = arg;
    uint32_t   t = ADD(&w->next, 1);
    matmul_prefetch(w, t);
    while (t < w->tiles) {
        uint32_t ahead = ADD(&w->next, 1);
        matmul_prefetch(w, ahead);
        uint32_t i0 = t / w->cols * w->ti, i1 = w->m - i0 < w->ti ? w->m : i0 + w->ti;
        uint32_t j0 = t % w->cols * w->tj, j1 = w->n - j0 < w->tj ? w->n : j0 + w->tj;
        uint32_t i = i0;
        for (; i + 2 <= i1; i += 2) {
            if (w->aligned) matmul_rows(w, i, 2, j0, j1, 1);
            else matmul_rows(w, i, 2, j0, j1, 0);
        }
        if (i < i1) matmul_rows(w, i, 1, j0, j1, 0);
        t = ahead;
    }
}

static uint32_t clamp_u32(uint32_t x, uint32_t lo, uint32_t hi) { return x < lo ? lo : x > hi ? hi : x; }

static void matmul_f32(Session *s, float *c, const float *a, const float *b, uint32_t m, uint32_t n, uint32_t k) {
    // About 16 KB of A and 32 KB of B per tile, but at least one tile per thread if m allows it.
    uint32_t  per_thread = (m + MAX_THREADS - 1) / MAX_THREADS;
    MatmulJob w = { .c = c, .a = a, .b = b, .m = m, .n = n, .k = k };
    w.ti        = clamp_u32(4096 / k, 2, per_thread < 2 ? 2 : per_thread);
    w.tj        = clamp_u32(8192 / k, 4, 1024) & ~3u;
    w.cols      = (n + w.tj - 1) / w.tj;
    w.aligned   = !(((uintptr_t) a | (uintptr_t) b | k * 4) % VLEN);
    w.tiles     = ((m + w.ti - 1) / w.ti) * w.cols;
    pool_run(&s->pool, matmul_worker, &w);
}

// ---- quantized GEMV
//
// ggml block formats, 32 weights each, no padding:
//   q8_0, 34 bytes: fp16 scale, int8 q[32].                               w[i] = scale * q[i]
//   q4_0, 18 bytes: fp16 scale, 16 bytes with q[i] in the low nibble and
//                   q[i + 16] in the high nibble of byte i.               w[i] = scale * (q[i] - 8)
//
// The weight stream is never unpacked into blocks. Instead x, quantized to q8_0, is written once
// in the weights' own framing: x's int8 lie where the matching weights lie in a row, with zeros
// under the block scales. Both block sizes are 2 mod 4, so no 4-byte lane holds weights of two
// blocks, and one vrmpy of the raw row with that stream yields int32 lanes that each belong to
// block (byte offset / block size). LaneCtl then broadcasts each block's scale to its lanes. A
// block's scale can lie in the previous vector, for the first few lanes only.

#define Q8_BLOCK 34u
#define Q4_BLOCK 18u
#define Q_N      32u  // weights per block

#define GEMV_CHUNK 16u  // most rows per claim. Claims are multiples of 4
#define GEMV_SLOTS 3u   // DMA buffers per thread: one in use, two filling
#define GEMV_AHEAD 2u   // prefetch distance in groups of 4 rows. The hardware queues 3 l2fetches

// Byte p of the output of vdelta(v, ctl) takes one path through the network, fixing its address
// bits from high to low. Adds the path from byte src to byte dst. All paths used here coexist.
static void delta_route(uint8_t *ctl, uint32_t dst, uint32_t src) {
    for (uint32_t bit = 64; bit; bit >>= 1) {
        if ((dst ^ src) & bit) ctl[(dst & ~(bit - 1)) | (src & (bit - 1))] |= bit;
    }
}

// The scale lands in the even halfword of its lanes. The odd halfword is unspecified.
static void init_lane_ctl(LaneCtl *ctl, uint32_t period, uint32_t block) {
    for (uint32_t v = 0; v < period; v++) {
        union { HVX_Vector v; uint8_t b[VLEN]; } cur, prev, lead;
        cur.v = prev.v = lead.v = Q6_V_vzero();
        for (uint32_t p = 0; p < VLEN; p++) {
            uint32_t at = v * VLEN + (p & ~3u), src = at / block * block + (p & 1);
            if (src < v * VLEN) {
                lead.b[p] = 0xff;
            } else if (!(p & 2)) {
                delta_route(cur.b, p, src - v * VLEN);
            }
        }
        // The lead lanes all belong to one block, so broadcast its scale to the whole vector.
        for (uint32_t p = 0; p < VLEN; p++) prev.b[p] = (p ^ (v * VLEN / block * block)) & (VLEN - 2);
        ctl[v].cur  = cur.v;
        ctl[v].prev = prev.v;
        ctl[v].lead = lead.v;
    }
}

typedef struct {
    const uint8_t *w;
    const float   *x;
    float         *y;
    const LaneCtl *ctl;
    uint32_t       m, vecs, tail;  // a row is vecs full vectors, then tail bytes
    size_t         stride;         // bytes per row
    // One entry per row vector, in VTCM.
    HVX_Vector *cur, *prev, *lead;  // LaneCtl
    HVX_Vector *xs;                 // scale of x per lane, qf32
    HVX_Vector *xq;                 // int8 x. For q4_0, the x of the low nibbles
    HVX_Vector *xh, *bias;          // q4_0 only: x of the high nibbles, and -8 * sum(x) per lane

    uint32_t     chunk;  // rows per claim
    uint8_t     *slots;  // MAX_THREADS * GEMV_SLOTS buffers of slot_bytes in VTCM, NULL to read W through L2
    uint32_t     slot_bytes;
    unsigned int next, tid, ready;  // ready: the tables are filled
} GemvJob;

#define GEMV_TABLES 7u

_Static_assert(VTCM_BYTES < 1u << 24, "a slot must fit a descriptor's 24-bit length");

// Fills the tables: quantizes x to q8_0 and writes it in the weights' framing.
static void gemv_prepare(const GemvJob *g, int q4) {
    enum { BATCH = 16 };
    const uint32_t       block = q4 ? Q4_BLOCK : Q8_BLOCK, period = q4 ? Q4_PERIOD : Q8_PERIOD;
    const uint32_t       blocks = g->stride / block;
    const float         *x = g->x;
    const HVX_Vector     sign = Q6_V_vsplat_R(0x80000000), abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector     half = splat_f32(0.5f), one = splat_f32(1.0f);
    const HVX_VectorPred body = Q6_Q_and_QQn(Q6_Q_vsetq_R(q4 ? 18 : 34), Q6_Q_vsetq_R(2));
    uint8_t             *xq = (uint8_t *) g->xq, *xh = (uint8_t *) g->xh, *xs = (uint8_t *) g->xs;
    const uint32_t       n_vec = g->vecs + (g->tail != 0);

    for (uint32_t i = 0, p = 0; i < n_vec; i++, p = p + 1 == period ? 0 : p + 1) {
        g->cur[i]  = g->ctl[p].cur;
        g->prev[i] = g->ctl[p].prev;
        g->lead[i] = g->ctl[p].lead;
    }

    // Each store below also zeroes what follows its block, except at the very end of the row.
    for (uint32_t i = n_vec - 1; i <= n_vec; i++) {
        g->xq[i] = g->xs[i] = Q6_V_vzero();
        if (q4) g->xh[i] = Q6_V_vzero();
    }
    for (uint32_t b0 = 0; b0 < blocks; b0 += BATCH, x += BATCH * Q_N) {
        const uint32_t nb = blocks - b0 < BATCH ? blocks - b0 : BATCH;
        union { HVX_Vector v; float f[VF]; } mx[BATCH];
        // Find all maxima before reading any: a scalar load right after an HVX store stalls.
        for (uint32_t j = 0; j < nb; j++) {
            // Non-negative IEEE floats order like integers.
            HVX_Vector v = Q6_V_vand_VV(loadu(x + j * Q_N), abs_mask);
            for (int s = 64; s >= 4; s >>= 1) v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, s));
            mx[j].v = v;
        }
        for (uint32_t j = 0; j < nb; j += 4) {
            HVX_Vector q[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            for (uint32_t i = 0; i < 4 && j + i < nb; i++) {
                float dx = mx[j + i].f[0] * (1.0f / 127.0f);
                if (dx < FLT_MIN) dx = 0.0f;  // 1 / dx would overflow
                if (dx > 0.0f) {
                    HVX_Vector v = loadu(x + (j + i) * Q_N);
                    HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, splat_f32(1.0f / dx)));
                    HVX_Vector h = Q6_V_vor_VV(half, Q6_V_vand_VV(v, sign));
                    t    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(t, h));
                    q[i] = __builtin_HEXAGON_V6_vconv_w_sf_128B(t);  // truncates
                }
                // From this block's first lane on. The next block overwrites what is not ours.
                storeu(xs + (((b0 + j + i) * (size_t) block + 3) & ~(size_t) 3),
                       Q6_Vqf32_vmpy_VsfVsf(splat_f32(dx), one));
            }
            HVX_Vector p = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q[3], q[2]), Q6_Vh_vpack_VwVw_sat(q[1], q[0]));
            for (uint32_t i = 0; i < 4 && j + i < nb; i++) {
                size_t at = (b0 + j + i) * (size_t) block;
                storeu(xq + at, Q6_V_vand_QV(body, Q6_V_vror_VR(p, 32 * i - 2)));
                if (q4) storeu(xh + at, Q6_V_vand_QV(body, Q6_V_vror_VR(p, 32 * i + 14)));
            }
        }
    }
    if (q4) {
        const HVX_Vector eight = Q6_Vb_vsplat_R(8);
        for (uint32_t i = 0; i < n_vec; i++) {
            HVX_Vector s = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(eight, g->xq[i]), eight, g->xh[i]);
            g->bias[i]   = Q6_Vw_vsub_VwVw(Q6_V_vzero(), s);
        }
    }
}

// acc += row vector v times x, for table entry i. last is the row's previous vector.
INLINE HVX_Vector gemv_step(const GemvJob *g, HVX_Vector acc, HVX_Vector v, HVX_Vector last, uint32_t i, const int q4) {
    const HVX_VectorPred lead = Q6_Q_vand_VR(g->lead[i], -1);
    HVX_Vector           dot;
    if (q4) {
        dot = Q6_Vw_vrmpyacc_VwVubVb(g->bias[i], Q6_V_vand_VV(v, Q6_Vb_vsplat_R(0x0f)), g->xq[i]);
        dot = Q6_Vw_vrmpyacc_VwVubVb(dot, Q6_Vub_vlsr_VubR(v, 4), g->xh[i]);
    } else {
        dot = Q6_Vw_vrmpy_VbVb(v, g->xq[i]);
    }
    HVX_Vector dh = Q6_V_vmux_QVV(lead, Q6_V_vdelta_VV(last, g->prev[i]), Q6_V_vdelta_VV(v, g->cur[i]));
    HVX_Vector d  = Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(dh, Q6_Vh_vsplat_R(0x3c00)));
    HVX_Vector s  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(d, g->xs[i]));
    return mac_qf32(acc, __builtin_HEXAGON_V6_vconv_sf_w_128B(dot), s);
}

// Lanes 0..3 of the IEEE result are the products of the four rows from w on.
INLINE HVX_Vector gemv_rows4(const GemvJob *g, const uint8_t *w, const int q4, const int aligned) {
    const GemvJob  t  = *g;  // a local copy cannot alias, so table addresses stay in registers
    const uint8_t *w0 = w, *w1 = w0 + t.stride, *w2 = w1 + t.stride, *w3 = w2 + t.stride;
    HVX_Vector     a0 = Q6_V_vzero(), a1 = a0, a2 = a0, a3 = a0, l0 = a0, l1 = a0, l2 = a0, l3 = a0;
    uint32_t       i;
#define LOADW(p) (aligned ? ((const HVX_Vector *) (p))[i] : loadu((p) + (size_t) i * VLEN))
    for (i = 0; i < t.vecs; i++) {
        HVX_Vector v0 = LOADW(w0), v1 = LOADW(w1), v2 = LOADW(w2), v3 = LOADW(w3);
        a0 = gemv_step(&t, a0, v0, l0, i, q4), l0 = v0;
        a1 = gemv_step(&t, a1, v1, l1, i, q4), l1 = v1;
        a2 = gemv_step(&t, a2, v2, l2, i, q4), l2 = v2;
        a3 = gemv_step(&t, a3, v3, l3, i, q4), l3 = v3;
    }
#undef LOADW
    if (t.tail) {
        const size_t at = (size_t) i * VLEN;
        a0 = gemv_step(&t, a0, load_tail(w0 + at, t.tail), l0, i, q4);
        a1 = gemv_step(&t, a1, load_tail(w1 + at, t.tail), l1, i, q4);
        a2 = gemv_step(&t, a2, load_tail(w2 + at, t.tail), l2, i, q4);
        a3 = gemv_step(&t, a3, load_tail(w3 + at, t.tail), l3, i, q4);
    }
    return hsum4_qf32(a0, a1, a2, a3);
}

// Lane 0 of the IEEE result is the product of the row at w.
static HVX_Vector gemv_row(const GemvJob *g, const uint8_t *w, const int q4) {
    HVX_Vector a = Q6_V_vzero(), l = a, v;
    uint32_t   i;
    for (i = 0; i < g->vecs; i++, w += VLEN) v = loadu(w), a = gemv_step(g, a, v, l, i, q4), l = v;
    if (g->tail) a = gemv_step(g, a, load_tail(w, g->tail), l, i, q4);
    return hsum4_qf32(a, Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero());
}

static inline void gemv_prefetch(const GemvJob *g, uint32_t row) {
    if (row < g->m) prefetch(g->w + row * g->stride, (uint64_t) (g->m - row < 4 ? g->m - row : 4) * g->stride);
}

// Computes rows r0 .. r0 + n - 1 from the copy of those rows at w. With l2, w is W itself, and the
// rows further on, continuing at row ahead after this chunk, are prefetched.
INLINE void gemv_chunk(const GemvJob *g, const uint8_t *w, uint32_t r0, uint32_t n, uint32_t ahead, const int l2,
                       const int q4, const int aligned) {
    HVX_Vector y = Q6_V_vzero();  // results enter at the top and move down
    uint32_t   r = 0;
    for (; r + 4 <= n; r += 4) {
        uint32_t pf = r + 4 * GEMV_AHEAD;
        if (l2) gemv_prefetch(g, pf < g->chunk ? r0 + pf : ahead + pf - g->chunk);
        y = Q6_V_valign_VVR(gemv_rows4(g, w + r * g->stride, q4, aligned), y, 16);
    }
    for (; r < n; r++) y = Q6_V_valign_VVR(gemv_row(g, w + r * g->stride, q4), y, 4);
    store_tail(g->y + r0, Q6_V_vror_VR(y, -(int) (n * 4)), n * 4);
}

static inline uint32_t chunk_rows(const GemvJob *g, uint32_t r0) { return g->m - r0 < g->chunk ? g->m - r0 : g->chunk; }

enum { TABLES_PENDING, TABLES_PENDING_SLEEPERS, TABLES_READY };  // GemvJob.ready, TernJob.ready

static void tables_publish(unsigned int *ready) {
    if (__atomic_exchange_n(ready, TABLES_READY, __ATOMIC_ACQ_REL) == TABLES_PENDING_SLEEPERS) {
        qurt_futex_wake(ready, (int) MAX_THREADS);
    }
}

static void tables_await(unsigned int *ready) {
    if (!spin_while(ready, TABLES_PENDING)) {
        unsigned int old = TABLES_PENDING;
        CAS(ready, &old, TABLES_PENDING_SLEEPERS);
    }
    while (LOAD(ready) != TABLES_READY) qurt_futex_wait(ready, TABLES_PENDING_SLEEPERS);
}

// The first thread to arrive fills the tables. The rows requested before this load meanwhile.
static void gemv_sync(GemvJob *g, uint32_t tid, int q4) {
    if (tid == 0) {
        gemv_prepare(g, q4);
        tables_publish(&g->ready);
    } else {
        tables_await(&g->ready);
    }
}

INLINE void gemv_worker(GemvJob *g, const int q4, const int aligned) {
    const uint32_t tid = ADD(&g->tid, 1);
    if (!g->slots) {
        uint32_t r0 = ADD(&g->next, g->chunk);
        for (uint32_t i = 0; i < GEMV_AHEAD; i++) gemv_prefetch(g, r0 + 4 * i);
        gemv_sync(g, tid, q4);
        while (r0 < g->m) {
            const uint32_t ahead = ADD(&g->next, g->chunk);  // claimed early so that it can be prefetched
            gemv_chunk(g, g->w + r0 * g->stride, r0, chunk_rows(g, r0), ahead, 1, q4, aligned);
            r0 = ahead;
        }
        return;
    }

    DmaDesc  desc[GEMV_SLOTS], *tail = NULL;
    uint32_t row[GEMV_SLOTS];
    uint8_t *slots = g->slots + tid * GEMV_SLOTS * g->slot_bytes;
    int      ok    = 1;
    for (uint32_t i = 0; i < GEMV_SLOTS; i++) {
        row[i] = ADD(&g->next, g->chunk);
        if (row[i] >= g->m) continue;
        dma_push(&tail, &desc[i], slots + i * g->slot_bytes, g->w + row[i] * g->stride, chunk_rows(g, row[i]) * g->stride);
    }
    gemv_sync(g, tid, q4);
    for (uint32_t i = 0; row[i] < g->m; i = i + 1 == GEMV_SLOTS ? 0 : i + 1) {
        uint8_t *slot = slots + i * g->slot_bytes;
        ok = ok && dma_wait(&desc[i]);
        gemv_chunk(g, ok ? slot : g->w + row[i] * g->stride, row[i], chunk_rows(g, row[i]), 0, 0, q4, aligned);
        row[i] = ADD(&g->next, g->chunk);
        if (ok && row[i] < g->m) {
            dma_push(&tail, &desc[i], slot, g->w + row[i] * g->stride, chunk_rows(g, row[i]) * g->stride);
        }
    }
    dma_finish(ok);
}

static void gemv_q8_aligned(void *g) { gemv_worker(g, 0, 1); }
static void gemv_q8_any(void *g) { gemv_worker(g, 0, 0); }
static void gemv_q4_aligned(void *g) { gemv_worker(g, 1, 1); }
static void gemv_q4_any(void *g) { gemv_worker(g, 1, 0); }

// y[m] = W[m, n] * x[n], W being rows of n / 32 q8_0 or q4_0 blocks. x is quantized to q8_0 first.
// in_ddr: DDR holds the current W, so DMA may read it past the L2.
static int gemv_q(Session *s, int q4, float *y, const uint8_t *w, const float *x, uint32_t m, uint32_t n, int in_ddr) {
    const uint32_t blocks = n / Q_N;
    const size_t   stride = (size_t) blocks * (q4 ? Q4_BLOCK : Q8_BLOCK);
    GemvJob        g = { .w = w, .x = x, .y = y, .m = m, .vecs = stride / VLEN, .tail = stride % VLEN, .stride = stride,
                             .chunk = GEMV_CHUNK, .ctl = q4 ? s->q4_ctl : s->q8_ctl };
    const uint32_t n_vec = g.vecs + (g.tail != 0);
    const size_t   each  = n_vec + 1;  // vectors per table. gemv_prepare() writes one extra

    const size_t bytes = each * GEMV_TABLES * VLEN;
    void        *heap  = NULL;
    HVX_Vector  *t     = bytes <= VTCM_BYTES ? (HVX_Vector *) vtcm_acquire(s) : NULL;
    if (!t && !(t = heap = memalign(VLEN, bytes))) return AEE_ENOMEMORY;
    g.cur  = t;
    g.prev = t + each;
    g.lead = t + each * 2;
    g.xs   = t + each * 3;
    g.xq   = t + each * 4;
    g.xh   = t + each * 5;
    g.bias = t + each * 6;

    if (in_ddr && !heap) {
        const uint32_t room = (VTCM_BYTES - bytes) / (MAX_THREADS * GEMV_SLOTS) & ~(VLEN - 1);
        const uint32_t rows = room / stride < GEMV_CHUNK ? room / stride & ~3u : GEMV_CHUNK;
        if (rows) {
            g.chunk      = rows;
            g.slots      = (uint8_t *) t + bytes;
            g.slot_bytes = (rows * stride + VLEN - 1) & ~(VLEN - 1);
        }
    }

    const int aligned = !(((uintptr_t) w | stride) % VLEN);
    pool_run(&s->pool, q4 ? (aligned ? gemv_q4_aligned : gemv_q4_any) : (aligned ? gemv_q8_aligned : gemv_q8_any), &g);
    free(heap);
    return AEE_SUCCESS;
}

// ---- ternary GEMV (glimmer-ternary-v1)
//
//   W[m][k] = trit * GAIN[gain] * 2^((scale - 128) / 24) * row[m]
//
// with one gain per 16 weights, one scale per 128 and one row factor. ABI.md documents the layout. A
// vector of trits holds 512 weights: 32 words of 16, so every int32 lane has one gain.
//
// The gains are 31, 43, 56 and 74 fiftieths, so everything within a block of 128 is exact integer
// arithmetic. That includes the scale of x: each group of 16 has scale rel / 256 of the whole vector's,
// with integer rel. Only the block sums become floats.
//
// Rows are computed in four lanes a, b, c and d by a sequence of simple loops that pass data on in VTCM.
// One big loop would need fewer loads, but it stalls on its long dependency chains where the iterations of
// these overlap. If a row is a whole number of vectors, each lane takes a run of consecutive rows, which
// makes the loops longer without making them any less simple.
//
// Every thread copies its rows to a slot in VTCM and computes from there. The kernel may read up to
// TERN_PAD bytes past the end of each array, and up to a full pass of rows, which only a slot allows.

#define TERN_BLOCK 128u  // weights per scale
#define TERN_VEC   512u  // weights per vector of trits
#define TERN_ROWS  32u   // most rows per claim
#define TERN_LOOP  64u   // vectors per lane that make a loop long enough
#define TERN_PAD   256u
#define TERN_STEP  8u    // tables have entries for a multiple of this many vectors per row
#define TERN_ALIGN 256u  // of the four arrays in the caller's buffer

#define TERN_REL_ONE  256    // rel of a group that holds the largest |x|
#define TERN_GAIN_ONE 50.0f

typedef struct {
    uint64_t g, s, r, end;  // byte offsets. The trits are at 0
} TernLayout;

// The arrays of m rows of k weights, each followed by pad bytes and aligned to `align`.
static TernLayout tern_layout(uint64_t m, uint64_t k, uint32_t pad, uint32_t align) {
#define UP(x) (((x) + pad + align - 1) & ~(uint64_t) (align - 1))
    TernLayout l;
    l.g   = UP(m * k / 4);
    l.s   = l.g + UP(m * k / 64);
    l.r   = l.s + UP(m * k / 128);
    l.end = l.r + m * 4;
#undef UP
    return l;
}

typedef struct {
    const uint8_t *w;
    const float   *x;
    float         *y;
    uint32_t       m, k, vecs;  // vectors of trits per row
    uint32_t       run, steps;  // rows per lane and pass, and their vectors in units of TERN_STEP
    TernLayout     from, to;    // of W and of a slot
    // x, quantized, `run` times over. Zero past k.
    HVX_Vector *xq;     // per vector of trits, 4 vectors: int8 x of the weights in bits 1:0, 3:2, 5:4 and 7:6
    HVX_Vector *rel;    // per vector of trits: int16 rel of each group, twice
    float       scale;  // of x, times all constants

    uint32_t     chunk;  // rows per claim
    uint8_t     *areas;  // one per thread: a TernTemp, then n_slots slots
    uint32_t     area_bytes, temp_bytes, n_slots, slot_bytes;
    int          dma;      // the slots are in VTCM and DDR holds the current W
    unsigned int next, tid, ready;
} TernJob;

#define PAIR(a) 31 | (a) << 8, 43 | (a) << 8, 56 | (a) << 8, 74 | (a) << 8
// Two gains, as bytes, for each value of a nibble. vlut16 reads entry i from word i.
static const uint32_t tern_gain_lut[VF] __attribute__((aligned(VLEN))) = { PAIR(31), PAIR(43), PAIR(56), PAIR(74) };
#undef PAIR
// 2^(j / 24) as IEEE bits.
static const uint32_t tern_exp_lut[VF] __attribute__((aligned(VLEN))) = {
    0x3f800000, 0x3f83c02d, 0x3f879c7d, 0x3f8b95c2, 0x3f8facd6, 0x3f93e299, 0x3f9837f0, 0x3f9cadc9,
    0x3fa14518, 0x3fa5fed7, 0x3faadc08, 0x3fafddb7, 0x3fb504f3, 0x3fba52d8, 0x3fbfc887, 0x3fc5672a,
    0x3fcb2ff5, 0x3fd12424, 0x3fd744fd, 0x3fdd93ce, 0x3fe411f0, 0x3feac0c7, 0x3ff1a1bf, 0x3ff8b651,
};

static inline HVX_Vector mul_sf(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b)); }

// 1 / a for normal a in 2^-126 .. 2^125, to within a few units in the last place.
static HVX_Vector recip_sf(HVX_Vector a) {
    const HVX_Vector two = splat_f32(2.0f);
    HVX_Vector       r   = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c7), a);  // within 13%; each step squares that
    for (int i = 0; i < 4; i++) {
        r = mul_sf(r, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(two, mul_sf(a, r))));
    }
    return r;
}

// Fills xq, rel and scale.
static void tern_prepare(TernJob *t) {
    const HVX_Vector sign = Q6_V_vsplat_R(0x80000000), abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector half = splat_f32(0.5f), rel_one = Q6_V_vsplat_R(TERN_REL_ONE);

    // The largest |x|. Non-negative IEEE floats order like integers.
    HVX_Vector max = Q6_V_vzero();
    for (uint32_t i = 0; i < t->k; i += VF) max = Q6_Vw_vmax_VwVw(max, Q6_V_vand_VV(loadu(t->x + i), abs_mask));
    for (int s = 4; s < (int) VLEN; s *= 2) max = Q6_Vw_vmax_VwVw(max, Q6_V_vror_VR(max, s));
    union { uint32_t u; float f; } top = { .u = Q6_R_vextract_VR(max, 0) };
    if (!(top.f >= FLT_MIN)) top.f = 1.0f;  // x quantizes to zeros

    const float inv = 1.0f / top.f;
    t->scale        = top.f * (1.0f / (127.0f * TERN_REL_ONE * TERN_GAIN_ONE));
    // Slightly below TERN_REL_ONE, so that rounding cannot lift an exact ratio to the next integer.
    const HVX_Vector rel_scale = splat_f32(TERN_REL_ONE * (1.0f - 0x1p-16f));
    const HVX_Vector vinv = splat_f32(inv), steps = splat_f32(127.0f * TERN_REL_ONE);

    for (uint32_t i = 0; i < t->vecs; i++) {
        const size_t at   = (size_t) i * TERN_VEC;
        const size_t left = t->k - at;
        const float *x    = t->x + at;
        HVX_Vector   part[16], v[16], a[16], q[16];
        if (left < TERN_VEC) {
            memset(part, 0, sizeof(part));
            memcpy(part, x, left * 4);
            x = (const float *) part;
        }
        // Lane g becomes the largest |x| of group g.
        for (uint32_t j = 0; j < 16; j++) {
            v[j] = loadu(x + j * VF);
            a[j] = Q6_V_vand_VV(v[j], abs_mask);
        }
        for (uint32_t n = 8; n; n /= 2) {
            for (uint32_t j = 0; j < n; j++) {
                HVX_VectorPair w = Q6_W_vdeal_VVR(a[2 * j + 1], a[2 * j], -4);
                a[j] = Q6_Vw_vmax_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w));
            }
        }
        HVX_Vector rel = __builtin_HEXAGON_V6_vconv_w_sf_128B(mul_sf(mul_sf(a[0], vinv), rel_scale));  // truncates
        rel = Q6_Vw_vmin_VwVw(Q6_Vw_vadd_VwVw(rel, Q6_V_vsplat_R(1)), rel_one);
        t->rel[i] = Q6_Vh_vpacke_VwVw(rel, rel);

        // Spread each group's factor over its 16 elements: the reductions above, backwards.
        a[0] = mul_sf(mul_sf(vinv, recip_sf(__builtin_HEXAGON_V6_vconv_sf_w_128B(rel))), steps);
        for (uint32_t n = 1; n < 16; n *= 2) {
            for (uint32_t j = n; j--;) {
                HVX_VectorPair w = Q6_W_vshuff_VVR(a[j], a[j], -4);
                a[2 * j]     = Q6_V_lo_W(w);
                a[2 * j + 1] = Q6_V_hi_W(w);
            }
        }
        for (uint32_t j = 0; j < 16; j++) {
            HVX_Vector h = Q6_V_vor_VV(half, Q6_V_vand_VV(v[j], sign));
            HVX_Vector r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(mul_sf(v[j], a[j]), h));
            q[j] = __builtin_HEXAGON_V6_vconv_w_sf_128B(r);
        }
        for (uint32_t j = 0; j < 8; j++) q[j] = Q6_Vh_vpack_VwVw_sat(q[2 * j + 1], q[2 * j]);
        for (uint32_t j = 0; j < 4; j++) q[j] = Q6_Vb_vpack_VhVh_sat(q[2 * j + 1], q[2 * j]);
        // Byte b of a word holds weights 4b .. 4b + 3, so deal x by its index mod 4.
        HVX_VectorPair lo = Q6_W_vdeal_VVR(q[1], q[0], -1), hi = Q6_W_vdeal_VVR(q[3], q[2], -1);
        HVX_VectorPair even = Q6_W_vdeal_VVR(Q6_V_lo_W(hi), Q6_V_lo_W(lo), -1);
        HVX_VectorPair odd  = Q6_W_vdeal_VVR(Q6_V_hi_W(hi), Q6_V_hi_W(lo), -1);
        HVX_Vector    *xq   = t->xq + (size_t) i * 4;
        xq[0] = Q6_V_lo_W(even), xq[1] = Q6_V_lo_W(odd), xq[2] = Q6_V_hi_W(even), xq[3] = Q6_V_hi_W(odd);
    }
    // memcpy() is slow within VTCM.
    for (size_t i = t->vecs, n = (size_t) t->run * t->vecs; i < n; i++) t->rel[i] = t->rel[i - t->vecs];
    for (size_t i = t->vecs * 4, n = i * t->run; i < n; i++) t->xq[i] = t->xq[i - t->vecs * 4];
}

// What the loops over the four lanes a, b, c, d pass on.
typedef struct {
    HVX_Vector *gab, *gcd;  // per vector of trits: int16 gain * rel of 32 groups of a (or c), then of b (or d)
    HVX_Vector *sab, *scd;  // per vector of trits: int32 sums over 2 groups, in the same order
    HVX_Vector *f;          // per 2 vectors: scale of each block, 2 x (4 blocks of a, of b, of c, of d)
} TernTemp;

// out[i] = gain * rel for two lanes whose gains are at g0 and g1.
static __attribute__((noinline)) void tern_gains(HVX_Vector *restrict out, const uint8_t *g0, const uint8_t *g1,
                                                 const HVX_Vector *restrict rel, uint32_t steps) {
    const HVX_Vector lut = loada(tern_gain_lut), low = Q6_Vb_vsplat_R(0x0f);
    for (uint32_t i = 0; i < steps; i++, g0 += 64, g1 += 64, out += 8, rel += 8) {
        // 8 bytes, or 32 groups, of one lane and then of the other. Each nibble becomes two gains.
        HVX_Vector     g  = Q6_V_lo_W(Q6_W_vshuff_VVR(loadu(g1), loadu(g0), -8));
        HVX_VectorPair n  = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(g, 4), Q6_V_vand_VV(g, low), -1);
        HVX_VectorPair u  = Q6_Wh_vlut16_VbVhR(Q6_V_lo_W(n), lut, 0), v = Q6_Wh_vlut16_VbVhR(Q6_V_hi_W(n), lut, 0);
        HVX_VectorPair ub = Q6_W_vshuff_VVR(Q6_V_hi_W(u), Q6_V_lo_W(u), -2);
        HVX_VectorPair vb = Q6_W_vshuff_VVR(Q6_V_hi_W(v), Q6_V_lo_W(v), -2);
        HVX_VectorPair h0 = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(ub)), h1 = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(ub));
        HVX_VectorPair h2 = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(vb)), h3 = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(vb));
        out[0] = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(h0), rel[0]), out[1] = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(h0), rel[1]);
        out[2] = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(h1), rel[2]), out[3] = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(h1), rel[3]);
        out[4] = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(h2), rel[4]), out[5] = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(h2), rel[5]);
        out[6] = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(h3), rel[6]), out[7] = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(h3), rel[7]);
    }
}

// 2^((s - 128) / 24) for the 64 uint16 s, as IEEE floats. lo and hi are the halves of tern_exp_lut's
// entries, hi less 6 in the exponent.
INLINE HVX_VectorPair tern_exp(HVX_Vector s, HVX_Vector lo, HVX_Vector hi) {
    // s + 16 = 24 e + j, so the result is 2^(j / 24) * 2^(e - 6). x * 171 >> 12 is x / 24 for x < 272.
    HVX_Vector x = Q6_Vh_vadd_VhVh(s, Q6_Vh_vsplat_R(16));
    HVX_Vector e = Q6_Vuh_vlsr_VuhR(Q6_Vh_vmpyi_VhVh(x, Q6_Vh_vsplat_R(171)), 12);
    HVX_Vector j = Q6_Vh_vsub_VhVh(x, Q6_Vh_vmpyi_VhVh(e, Q6_Vh_vsplat_R(24)));
    // vlut16 looks up entries 0 .. 15 with a last argument of 0 and 16 .. 31 with 1.
    HVX_VectorPair l = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(j, lo, 0), j, lo, 1);
    HVX_VectorPair h = Q6_Wh_vlut16or_WhVbVhR(Q6_Wh_vlut16_VbVhR(j, hi, 0), j, hi, 1);
    return Q6_W_vshuff_VVR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(h), Q6_Vh_vasl_VhR(e, 7)), Q6_V_lo_W(l), -2);
}

// Fills TernTemp.f from the scales of four lanes, `stride` bytes apart.
static __attribute__((noinline)) void tern_factors(HVX_Vector *restrict out, const uint8_t *s, uint32_t stride,
                                                   uint32_t steps) {
    const HVX_Vector lo = loada(tern_exp_lut);
    const HVX_Vector hi = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(lo, 16), Q6_V_vsplat_R(6 << 7));
    const uint8_t   *s1 = s + stride, *s2 = s1 + stride, *s3 = s2 + stride;
    for (uint32_t i = 0; i < steps; i++, s += 32, s1 += 32, s2 += 32, s3 += 32, out += 4) {
        HVX_Vector     ac = Q6_V_lo_W(Q6_W_vshuff_VVR(loadu(s2), loadu(s), -4));
        HVX_Vector     bd = Q6_V_lo_W(Q6_W_vshuff_VVR(loadu(s3), loadu(s1), -4));
        HVX_VectorPair h  = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(Q6_W_vshuff_VVR(bd, ac, -4)));
        HVX_VectorPair f0 = tern_exp(Q6_V_lo_W(h), lo, hi), f1 = tern_exp(Q6_V_hi_W(h), lo, hi);
        out[0] = Q6_V_lo_W(f0), out[1] = Q6_V_hi_W(f0), out[2] = Q6_V_lo_W(f1), out[3] = Q6_V_hi_W(f1);
    }
}

// 64 times the dot product of the 16 trits in each lane of v with x. A code is a 2-bit two's
// complement number, so shifted to the top of its byte it is the trit times 64.
INLINE HVX_Vector tern_dot(HVX_Vector v, HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3) {
    const HVX_Vector top = Q6_Vb_vsplat_R(0xc0);
    HVX_Vector       d   = Q6_Vw_vrmpy_VbVb(Q6_V_vand_VV(Q6_Vw_vasl_VwR(v, 6), top), x0);
    d = Q6_Vw_vrmpyacc_VwVbVb(d, Q6_V_vand_VV(Q6_Vw_vasl_VwR(v, 4), top), x1);
    d = Q6_Vw_vrmpyacc_VwVbVb(d, Q6_V_vand_VV(Q6_Vw_vasl_VwR(v, 2), top), x2);
    return Q6_Vw_vrmpyacc_VwVbVb(d, Q6_V_vand_VV(v, top), x3);
}

// Fills TernTemp.sab and scd from the trits of four lanes, `stride` bytes apart.
static __attribute__((noinline)) void tern_dots(HVX_Vector *restrict sab, HVX_Vector *restrict scd,
                                                const uint8_t *restrict a, uint32_t stride,
                                                const HVX_Vector *restrict xq, const HVX_Vector *restrict gab,
                                                const HVX_Vector *restrict gcd, uint32_t vecs) {
    const uint8_t *b = a + stride, *c = b + stride, *d = c + stride;
    for (uint32_t i = 0; i < vecs; i++, a += VLEN, b += VLEN, c += VLEN, d += VLEN, xq += 4) {
        const HVX_Vector x0 = xq[0], x1 = xq[1], x2 = xq[2], x3 = xq[3];
        HVX_Vector       da = tern_dot(loadu(a), x0, x1, x2, x3), db = tern_dot(loadu(b), x0, x1, x2, x3);
        HVX_Vector       dc = tern_dot(loadu(c), x0, x1, x2, x3), dd = tern_dot(loadu(d), x0, x1, x2, x3);
        // The dot products fit int16: |dot| <= 16 * 127. After the deal, neighbours share a block.
        sab[i] = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vdeal_Vh(Q6_Vh_vasr_VwVwR(db, da, 6)), gab[i]);
        scd[i] = Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vdeal_Vh(Q6_Vh_vasr_VwVwR(dd, dc, 6)), gcd[i]);
    }
}

// The same for aligned trits, in 16 packets per iteration; the compiler gets no better than 23. All of W
// passes through this loop.
//
// Two iterations overlap: the start of the next one, up to its first products, runs during the end of this
// one. So the loop runs once more than it has vectors. The first time around it stores garbage to sab[-1]
// and scd[-1], and reads gab[-1] and gcd[-1]. The last time around it reads one vector too many of the
// trits and xq.
//
// What decides the order: at most one shift per packet, two packets from vand to vrmpy, and the products
// of one accumulator in consecutive packets. Breaking either of the last two costs 2 cycles.
static __attribute__((noinline)) void tern_dots_aligned(HVX_Vector *sab, HVX_Vector *scd, const uint8_t *a,
                                                        uint32_t stride, const HVX_Vector *xq,
                                                        const HVX_Vector *gab, const HVX_Vector *gcd,
                                                        uint32_t vecs) {
    const uint8_t *b = a + stride, *c = b + stride, *d = c + stride;
    register uint32_t six __asm__("r7") = 6;  // vasr takes r0 .. r7 only
    sab--, scd--, gab--, gcd--, xq += 2;
    __asm__ volatile(
        "    { m0 = %[step]; v30 = vsplat(%[mask]) }\n"
        "    loop0(1f,%[n])\n"
        "    .p2align 5\n"
        "1:  { v2.w += vrmpy(v12.b,v1.b); v5.w += vrmpy(v9.b,v1.b); v3 = vand(v3,v30); v4 = vmem(%[b]++#1) }\n"
        "    { v2.w += vrmpy(v10.b,v8.b); v5.w += vrmpy(v11.b,v8.b); v1 = vmem(%[a]++#1) }\n"
        "    { v2.w += vrmpy(v6.b,v0.b); v5.w += vrmpy(v3.b,v0.b); v3.h = vdeal(v7.h); v0.w = vasl(v4.w,%[s4]) }\n"
        "    { v6.w = vasl(v1.w,%[s2]); v7 = vand(v0,v30); v0 = vmem(%[x]+#1) }\n"
        "    { v31.tmp = vmem(%[gab]++#1); v2.w = vdmpy(v3.h,v31.h):sat; v3.h = vasr(v5.w,v2.w,%[six]); v5 = vand(v6,v30) }\n"
        "    { v8.w = vasl(v1.w,%[s6]); v6 = vand(v1,v30); v2 = vmem(%[x]+#-2); vmem(%[sab]++#1) = v2 }\n"
        "    { v10.h = vdeal(v3.h); v3.w = vasl(v1.w,%[s4]); v8 = vand(v8,v30); v1 = vmem(%[x]+#-1) }\n"
        "    { v11.w = vasl(v4.w,%[s6]); v13 = vand(v3,v30); v9 = vand(v4,v30); v3 = vmem(%[d]++#1) }\n"
        "    { v31.tmp = vmem(%[gcd]++#1); v10.w = vdmpy(v10.h,v31.h):sat; v11.w = vasl(v4.w,%[s2]); v4 = vand(v11,v30) }\n"
        "    { v11.w = vasl(v3.w,%[s2]); v14 = vand(v11,v30); v12 = vmem(%[c]++#1); vmem(%[scd]++#1) = v10 }\n"
        "    { v4.w = vrmpy(v8.b,v2.b); v10.w = vrmpy(v4.b,v2.b); v15.w = vasl(v12.w,%[s6]); v8 = vmem(%[x]++m0) }\n"
        "    { v4.w += vrmpy(v13.b,v1.b); v10.w += vrmpy(v7.b,v1.b); v13.w = vasl(v3.w,%[s6]); v7 = vand(v15,v30) }\n"
        "    { v4.w += vrmpy(v5.b,v8.b); v10.w += vrmpy(v14.b,v8.b); v13.w = vasl(v3.w,%[s4]); v5 = vand(v13,v30) }\n"
        "    { v4.w += vrmpy(v6.b,v0.b); v10.w += vrmpy(v9.b,v0.b); v6.w = vasl(v12.w,%[s4]); v9 = vand(v13,v30) }\n"
        "    { v13.w = vasl(v12.w,%[s2]); v12 = vand(v6,v30); v6 = vand(v12,v30); v11 = vand(v11,v30) }\n"
        "    { v2.w = vrmpy(v7.b,v2.b); v5.w = vrmpy(v5.b,v2.b); v7.h = vasr(v10.w,v4.w,%[six]); v10 = vand(v13,v30) }:endloop0\n"
        : [a] "+r"(a), [b] "+r"(b), [c] "+r"(c), [d] "+r"(d), [x] "+r"(xq), [gab] "+r"(gab), [gcd] "+r"(gcd),
          [sab] "+r"(sab), [scd] "+r"(scd)
        : [n] "r"(vecs + 1), [step] "r"(4 * VLEN), [mask] "r"(0xc0c0c0c0), [six] "r"(six), [s6] "r"(6), [s4] "r"(4),
          [s2] "r"(2)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v30", "v31", "m0", "lc0", "sa0", "usr", "memory");
}

// Adds neighbouring int32 lanes of u, then of v.
INLINE HVX_Vector add_pairs(HVX_Vector v, HVX_Vector u) {
    HVX_VectorPair w = Q6_W_vdeal_VVR(v, u, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w));
}

// out = the products of the blocks (qf32), arranged like f.
static __attribute__((noinline)) void tern_products(HVX_Vector *restrict out, const HVX_Vector *restrict sab,
                                                    const HVX_Vector *restrict scd, const HVX_Vector *restrict f,
                                                    uint32_t vecs) {
    for (uint32_t i = 0; i < (vecs + 1) / 2; i++, sab += 2, scd += 2) {
        // A block sum is at most 8 * 2032 * 74 * 256 < 2^29.
        HVX_Vector blocks = add_pairs(add_pairs(scd[1], sab[1]), add_pairs(scd[0], sab[0]));
        out[i] = Q6_Vqf32_vmpy_VsfVsf(__builtin_HEXAGON_V6_vconv_sf_w_128B(blocks), f[i]);
    }
}

// Adds the products of one row per lane, half a vector per vector of trits. Lanes 0 .. 3 of the result are
// the sums of a, b, c and d.
INLINE HVX_Vector tern_sum(const uint8_t *restrict p, uint32_t vecs) {
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t i = 0; i < vecs / 2; i++, p += VLEN) acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, loadu(p));
    if (vecs % 2) acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vand_QV(Q6_Q_vsetq_R(VLEN / 2), loadu(p)));
    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, 64));
    for (int i = 0; i < 2; i++) {
        HVX_VectorPair w = Q6_W_vdeal_VVR(acc, acc, -4);
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(w), Q6_V_hi_W(w));
    }
    return Q6_Vsf_equals_Vqf32(acc);
}

// Computes rows r0 .. r0 + n - 1, n <= TERN_ROWS, from the copy of those rows in slot.
static void tern_chunk(const TernJob *t, const TernTemp *u, const uint8_t *slot, uint32_t r0, uint32_t n) {
    const uint32_t run = t->run, vecs = run * t->vecs;
    const uint32_t qs = t->k / 4, gs = t->k / 64, ss = t->k / 128;  // bytes per row
    const HVX_Vector scale = splat_f32(t->scale);
    for (uint32_t r = 0; r < n; r += 4 * run) {
        const uint8_t *q = slot + r * qs, *g = slot + t->to.g + r * gs, *row = slot + t->to.r + r * 4;
        tern_gains(u->gab, g, g + run * gs, t->rel, t->steps);
        tern_gains(u->gcd, g + 2 * run * gs, g + 3 * run * gs, t->rel, t->steps);
        tern_factors(u->f, slot + t->to.s + r * ss, run * ss, t->steps);
        (qs % VLEN ? tern_dots : tern_dots_aligned)(u->sab, u->scd, q, run * qs, t->xq, u->gab, u->gcd, vecs);
        HVX_Vector *p = u->gab, y[TERN_ROWS / 4];
        tern_products(p, u->sab, u->scd, u->f, vecs);
        for (uint32_t i = 0; i < run; i++) {
            y[i] = tern_sum((const uint8_t *) p + (size_t) i * t->vecs * (VLEN / 2), t->vecs);
        }
        // Interleave the rows of each lane, so that y[0] has all of a, then of b, c and d.
        for (uint32_t h = run / 2; h; h /= 2) {
            for (uint32_t i = 0; i < h; i++) y[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(y[i + h], y[i], -4));
        }
        const uint32_t left = n - r < 4 * run ? n - r : 4 * run;
        store_tail(t->y + r0 + r, mul_sf(mul_sf(y[0], scale), loadu(row)), left * 4);
    }
}

typedef struct {
    const uint8_t *src;
    uint32_t       dst, bytes;
} TernSpan;

// Where the four arrays of rows r0 .. r0 + n - 1 lie in W, and their offsets in a slot.
static void tern_spans(const TernJob *t, TernSpan s[4], uint32_t r0, uint32_t n) {
    const uint32_t k = t->k;
    s[0] = (TernSpan) { t->w + (size_t) r0 * (k / 4), 0, n * (k / 4) };
    s[1] = (TernSpan) { t->w + t->from.g + (size_t) r0 * (k / 64), t->to.g, n * (k / 64) };
    s[2] = (TernSpan) { t->w + t->from.s + (size_t) r0 * (k / 128), t->to.s, n * (k / 128) };
    s[3] = (TernSpan) { t->w + t->from.r + (size_t) r0 * 4, t->to.r, n * 4 };
}

static void tern_worker(void *arg) {
    TernJob       *t     = arg;
    const uint32_t tid   = ADD(&t->tid, 1), entries = t->steps * TERN_STEP;
    HVX_Vector    *temp  = (HVX_Vector *) (t->areas + (size_t) tid * t->area_bytes);
    uint8_t       *slots = (uint8_t *) temp + t->temp_bytes;
    // Each array has a vector to spare in front, for tern_dots_aligned().
    const TernTemp u = { temp + 1, temp + entries + 2, temp + entries * 2 + 3, temp + entries * 3 + 4,
                         temp + entries * 4 + 4 };
    DmaDesc        desc[GEMV_SLOTS][4], *tail = NULL;
    TernSpan       span[4];
    uint32_t       row[GEMV_SLOTS];
    int            ok = t->dma;

#define ROWS(r0)    (t->m - (r0) < t->chunk ? t->m - (r0) : t->chunk)
#define FETCH(i)                                                                                            \
    do {                                                                                                    \
        row[i] = ADD(&t->next, t->chunk);                                                                   \
        if (!ok || row[i] >= t->m) break;                                                                   \
        tern_spans(t, span, row[i], ROWS(row[i]));                                                          \
        for (uint32_t j = 0; j < 4; j++) {                                                                  \
            dma_push(&tail, &desc[i][j], slots + (size_t) (i) * t->slot_bytes + span[j].dst, span[j].src, span[j].bytes); \
        }                                                                                                   \
    } while (0)

    for (uint32_t i = 0; i < t->n_slots; i++) FETCH(i);
    if (tid == 0) {
        tern_prepare(t);
        tables_publish(&t->ready);
    } else {
        tables_await(&t->ready);
    }
    for (uint32_t i = 0; row[i] < t->m; i = i + 1 == t->n_slots ? 0 : i + 1) {
        uint8_t *slot = slots + (size_t) i * t->slot_bytes;
        for (uint32_t j = 0; ok && j < 4; j++) ok = dma_wait(&desc[i][j]);
        if (!ok) {
            tern_spans(t, span, row[i], ROWS(row[i]));
            for (uint32_t j = 0; j < 4; j++) memcpy(slot + span[j].dst, span[j].src, span[j].bytes);
        }
        tern_chunk(t, &u, slot, row[i], ROWS(row[i]));
        FETCH(i);
    }
#undef FETCH
#undef ROWS
    if (t->dma) dma_finish(ok);
}

// Sizes a thread's area for `rows` rows per claim and returns the bytes needed for all threads and tables.
static uint64_t tern_size(TernJob *t, uint32_t rows, uint32_t n_slots) {
    t->run = 1;
    while (t->k % TERN_VEC == 0 && t->run * t->vecs < TERN_LOOP && t->run * 8 <= rows) t->run *= 2;
    t->steps = (t->run * t->vecs + TERN_STEP - 1) / TERN_STEP;
    const uint64_t entries = (uint64_t) t->steps * TERN_STEP;
    t->chunk      = rows;
    t->n_slots    = n_slots;
    t->to         = tern_layout(rows, t->k, TERN_PAD, VLEN);
    t->slot_bytes = (t->to.end + VLEN - 1) & ~(VLEN - 1);
    t->temp_bytes = (entries * 9 / 2 + 4) * VLEN;
    t->area_bytes = t->temp_bytes + n_slots * t->slot_bytes;
    return (uint64_t) t->area_bytes * MAX_THREADS + entries * 5 * VLEN;
}

// y[m] = W[m, k] * x[k]. in_ddr: DDR holds the current W, so DMA may read it past the L2.
static int gemv_tern(Session *s, float *y, const uint8_t *w, const float *x, uint32_t m, uint32_t k, int in_ddr) {
    TernJob t = { .w = w, .x = x, .y = y, .m = m, .k = k, .vecs = (k + TERN_VEC - 1) / TERN_VEC,
                  .from = tern_layout(m, k, 0, TERN_ALIGN) };

    // As many rows per claim as fit VTCM. A run of more than one row implies a k for which TERN_ROWS do.
    void    *heap = NULL;
    uint8_t *p    = NULL;
    uint32_t rows = TERN_ROWS;
    while (rows && tern_size(&t, rows, in_ddr ? GEMV_SLOTS : 1) > VTCM_BYTES) rows -= 4;
    if (rows) p = vtcm_acquire(s);
    if (p) {
        t.dma = in_ddr;
    } else {
        const uint64_t bytes = tern_size(&t, 4, 1);
        if (bytes > INT32_MAX || !(p = heap = memalign(VLEN, bytes))) return AEE_ENOMEMORY;
    }
    t.xq    = (HVX_Vector *) p;
    t.rel   = t.xq + (size_t) t.steps * TERN_STEP * 4;
    t.areas = (uint8_t *) (t.rel + (size_t) t.steps * TERN_STEP);
    pool_run(&s->pool, tern_worker, &t);
    free(heap);
    return AEE_SUCCESS;
}

// Each of m rows: out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]. All rows share w[n].
static void rmsnorm_f32(float *out, const float *x, const float *w, uint32_t m, uint32_t n, float eps) {
    for (uint32_t r = 0; r < m; r++, x += n, out += n) {
        HVX_Vector scale = splat_f32(1.0f / sqrtf(dot_f32(x, x, n) / (float) n + eps));
        uint32_t   i     = 0;
        for (; i + VF <= n; i += VF) {
            HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(loadu(x + i), scale));
            storeu(out + i, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, loadu(w + i))));
        }
        if (i < n) {
            uint32_t   t = (n - i) * 4;
            HVX_Vector v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(load_tail(x + i, t), scale));
            store_tail(out + i, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, load_tail(w + i, t))), t);
        }
    }
}

// ---------------------------------------------------------------------------- exec_op

#define MIN_THREADED_MACS 65536u

// Resolves ref to a pointer to `bytes` readable/writable bytes, or NULL if out of range or
// misaligned. inl/n_inl are the call's inline data buffers of the matching direction.
static uint8_t *resolve(const Session *s, BloodRef ref, uint64_t bytes, uint32_t align,
                        const remote_arg *inl, uint32_t n_inl) {
    uint8_t *base;
    uint64_t size;
    uint32_t i = ref.buf & ~BLOOD_REF_MAPPED;
    if (ref.buf & BLOOD_REF_MAPPED) {
        if (i >= MAX_MAPS || !s->map[i].size) return NULL;
        base = s->map[i].va;
        size = s->map[i].size;
    } else {
        if (i >= n_inl) return NULL;
        base = inl[i].buf.pv;
        size = inl[i].buf.nLen;
    }
    if (!base || ref.off > size || bytes > size - ref.off) return NULL;
    base += ref.off;
    return (uintptr_t) base % align ? NULL : base;
}

static inline int overlaps(const uint8_t *a, uint64_t na, const uint8_t *b, uint64_t nb) {
    return (uintptr_t) a < (uintptr_t) b + nb && (uintptr_t) b < (uintptr_t) a + na;
}

static int cache_sync(const void *p, uint64_t bytes) {
    return qurt_mem_cache_clean((qurt_addr_t) p, (qurt_size_t) bytes, QURT_MEM_CACHE_FLUSH_INVALIDATE,
                                QURT_MEM_DCACHE) == QURT_EOK ? AEE_SUCCESS : AEE_EFAILED;
}

static int run_op(Session *s, const BloodOpReq *q, const remote_arg *in, uint32_t n_in,
                  const remote_arg *out, uint32_t n_out) {
    const uint64_t m = q->m, n = q->n, k = q->k;
    uint64_t       na, nb, no;  // operand sizes in bytes
    uint32_t       a_align = 4, block = Q8_BLOCK;
    int            elementwise = 0;

    if (q->flags & ~BLOOD_F_ALL) return AEE_EBADPARM;
    if (m > MAX_DIM || n > MAX_DIM || k > MAX_DIM) return AEE_EBADPARM;
    switch (q->op) {
        case OP_VEC_ADD_F32:
            na = nb = no = n * 4;
            elementwise  = 1;
            break;
        case OP_MATMUL_F32:
            na = m * k * 4;
            nb = n * k * 4;
            no = m * n * 4;
            break;
        case OP_GEMV_Q4_0: block = Q4_BLOCK;  // fall through
        case OP_GEMV_Q8_0:
            if (n % Q_N) return AEE_EBADPARM;
            na      = m * (n / Q_N) * block;
            nb      = n * 4;
            no      = m * 4;
            a_align = 1;
            break;
        case OP_TERN_PULI_GEMV:
            if (n % TERN_BLOCK) return AEE_EBADPARM;
            na = m && n ? tern_layout(m, n, 0, TERN_ALIGN).end : 0;
            nb = n * 4;
            no = m * 4;
            break;
        case OP_RMSNORM_F32:
            na = no     = m * n * 4;
            nb          = n * 4;
            elementwise = 1;
            break;
        default:
            return AEE_EUNSUPPORTED;
    }
    if (!na || !nb || !no) return AEE_EBADPARM;

    uint8_t *a = resolve(s, q->a, na, a_align, in, n_in);
    uint8_t *b = resolve(s, q->b, nb, 4, in, n_in);
    uint8_t *o = resolve(s, q->out, no, 4, out, n_out);
    if (!a || !b || !o) return AEE_EBADPARM;
    // Elementwise ops may run exactly in place; any other overlap would read clobbered data.
    if (overlaps(o, no, a, na) && !(elementwise && o == a)) return AEE_EBADPARM;
    if (overlaps(o, no, b, nb) && !(q->op == OP_VEC_ADD_F32 && o == b)) return AEE_EBADPARM;

    // Small ops finish before a worker would wake up.
    int threaded = q->op == OP_GEMV_Q8_0 || q->op == OP_GEMV_Q4_0 || q->op == OP_TERN_PULI_GEMV || q->op == OP_MATMUL_F32;
    if (threaded && m * n * (q->op == OP_MATMUL_F32 ? k : 1) >= MIN_THREADED_MACS) pool_begin(&s->pool);

    // FastRPC maintains caches for inline buffers. Mapped ones are ours to maintain.
    const int a_mapped = (q->a.buf & BLOOD_REF_MAPPED) != 0;
    int       err      = AEE_SUCCESS;
    if (a_mapped && !(q->flags & BLOOD_F_A_CLEAN)) err = cache_sync(a, na);
    if (!err && (q->b.buf & BLOOD_REF_MAPPED) && !(q->flags & BLOOD_F_B_CLEAN)) err = cache_sync(b, nb);
    if (err) return err;

    switch (q->op) {
        case OP_VEC_ADD_F32: vec_add_f32((float *) o, (float *) a, (float *) b, q->n); break;
        case OP_MATMUL_F32:  matmul_f32(s, (float *) o, (float *) a, (float *) b, q->m, q->n, q->k); break;
        case OP_GEMV_Q8_0:   err = gemv_q(s, 0, (float *) o, a, (float *) b, q->m, q->n, a_mapped); break;
        case OP_GEMV_Q4_0:   err = gemv_q(s, 1, (float *) o, a, (float *) b, q->m, q->n, a_mapped); break;
        case OP_TERN_PULI_GEMV: err = gemv_tern(s, (float *) o, a, (float *) b, q->m, q->n, a_mapped); break;
        case OP_RMSNORM_F32: rmsnorm_f32((float *) o, (float *) a, (float *) b, q->m, q->n, q->eps); break;
    }
    if (!err && (q->out.buf & BLOOD_REF_MAPPED) && !(q->flags & BLOOD_F_OUT_NOFLUSH)) err = cache_sync(o, no);
    return err;
}

// Runs n ops in order and stops at the first that fails. Returns how many succeeded.
static uint32_t run_ops(Session *s, const uint8_t *reqs, uint32_t n, const remote_arg *in, uint32_t n_in,
                        const remote_arg *out, uint32_t n_out, int32_t *status) {
    uint32_t i;
    *status = AEE_SUCCESS;
    qurt_mutex_lock(&s->lock);
    int locked = qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK;
    for (i = 0; i < n; i++) {
        BloodOpReq q;
        memcpy(&q, reqs + (size_t) i * sizeof(q), sizeof(q));
        if (q.op == OP_PING) continue;
        if ((*status = run_op(s, &q, in, n_in, out, n_out))) break;
    }
    pool_end(&s->pool);
    vtcm_release(s);
    if (locked) qurt_hvx_unlock();
    qurt_mutex_unlock(&s->lock);
    return i;
}

// ---------------------------------------------------------------------------- methods
//
// Only a malformed envelope fails the FastRPC call itself. Everything else is reported in the
// response's status field: the Windows FastRPC stack delivers some DSP return codes to the host
// as 0 (observed with AEE_ENOSUCHMAP), and need not copy outputs back when a call fails.

static int do_open(remote_arg *pra) {
    // pra[0] = { uint32 uri_len }, pra[1] = uri, pra[2] = returned handle.
    // The loader has already consumed the URI, so it is not needed here.
    Session *s = memalign(VLEN, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    memset(s, 0, sizeof(*s));
    qurt_mutex_init(&s->lock);
    init_lane_ctl(s->q8_ctl, Q8_PERIOD, Q8_BLOCK);
    init_lane_ctl(s->q4_ctl, Q4_PERIOD, Q4_BLOCK);
    power_vote(s);
    pool_start(&s->pool);
    pra[2].h64 = (uintptr_t) s;
    return AEE_SUCCESS;
}

static int do_close(remote_arg *pra) {
    Session *s = (Session *) (uintptr_t) pra[0].h64;
    if (!s) return AEE_EBADPARM;
    pool_stop(&s->pool);
    if (s->vtcm_ctx) HAP_compute_res_release(s->vtcm_ctx);
    power_release(s);
    for (uint32_t i = 0; i < MAX_MAPS; i++) {
        if (s->map[i].size) HAP_munmap(s->map[i].va, (int) s->map[i].size);
    }
    qurt_mutex_destroy(&s->lock);
    free(s);
    return AEE_SUCCESS;
}

static int do_hwinfo(remote_arg *pra) {
    if (pra[0].buf.nLen < sizeof(BloodHwInfo)) return AEE_EBADPARM;
    unsigned int       vtcm = 0;
    compute_res_attr_t attr;
    if (HAP_compute_res_query_VTCM(0, &vtcm, NULL, NULL, NULL)) vtcm = 0;
    // There is no HMX unit count API. v73 cDSPs have one unit; report it if it can be requested.
    int hmx = !HAP_compute_res_attr_init(&attr) && !HAP_compute_res_attr_set_hmx_param(&attr, 1);

    BloodHwInfo info = {
        .magic           = BLOOD_MAGIC,
        .arch            = __HEXAGON_ARCH__,
        .n_hvx           = ((uint32_t) qurt_hvx_get_units() >> 8) & 0xff,  // bits 15:8 = 128B units
        .n_hmx           = hmx,
        .vtcm_size_bytes = vtcm,
        .reserved        = HAP_perf_get_time_us(),
    };
    memcpy(pra[0].buf.pv, &info, sizeof(info));
    return AEE_SUCCESS;
}

static int do_exec(Session *s, uint32_t n_in, uint32_t n_out, remote_arg *pra) {
    remote_arg *out = pra + n_in;
    if (pra[0].buf.nLen < sizeof(BloodOpReq) || out[0].buf.nLen < sizeof(BloodOpRsp)) return AEE_EBADPARM;

    BloodOpReq q;
    BloodOpRsp r = { 0 };
    memcpy(&q, pra[0].buf.pv, sizeof(q));
    uint64_t t0 = HAP_perf_get_time_us(), c0 = HAP_perf_get_pcycles();
    if (q.op == OP_PING) {
        r.val = q.val + 1;
    } else {
        run_ops(s, (const uint8_t *) &q, 1, pra + 1, n_in - 1, out + 1, n_out - 1, &r.status);
    }
    r.dsp_time_us     = HAP_perf_get_time_us();
    r.elapsed_us      = r.dsp_time_us - t0;
    r.elapsed_pcycles = HAP_perf_get_pcycles() - c0;
    memcpy(out[0].buf.pv, &r, sizeof(r));
    return AEE_SUCCESS;
}

static int do_batch(Session *s, remote_arg *pra) {
    const uint32_t bytes = pra[0].buf.nLen;
    if (!bytes || bytes % sizeof(BloodOpReq) || pra[1].buf.nLen < sizeof(BloodBatchRsp)) return AEE_EBADPARM;

    BloodBatchRsp r;
    uint64_t t0 = HAP_perf_get_time_us(), c0 = HAP_perf_get_pcycles();
    r.ops_completed = run_ops(s, pra[0].buf.pv, bytes / sizeof(BloodOpReq), NULL, 0, NULL, 0, &r.status);
    r.total_dsp_us  = HAP_perf_get_time_us() - t0;
    r.total_pcycles = HAP_perf_get_pcycles() - c0;
    memcpy(pra[1].buf.pv, &r, sizeof(r));
    return AEE_SUCCESS;
}

static int do_map(Session *s, remote_arg *pra) {
    BloodMapReq q;
    BloodMapRsp r = { .status = AEE_ENOMEMORY };  // no free slot
    if (pra[0].buf.nLen < sizeof(q) || pra[1].buf.nLen < sizeof(BloodMapRsp)) return AEE_EBADPARM;
    memcpy(&q, pra[0].buf.pv, sizeof(q));
    if (q.fd < 0 || !q.size || q.size > INT32_MAX) return AEE_EBADPARM;  // HAP_mmap takes an int length

    qurt_mutex_lock(&s->lock);
    for (uint32_t i = 0; i < MAX_MAPS; i++) {
        if (s->map[i].size) continue;
        void *va = HAP_mmap(NULL, (int) q.size, HAP_PROT_READ | HAP_PROT_WRITE, 0, q.fd, 0);
        if (va == (void *) -1 || !va) {
            r.status = AEE_EMMAP;
            break;
        }
        s->map[i].va   = va;
        s->map[i].size = q.size;
        r.buf_id       = BLOOD_REF_MAPPED | i;
        r.status       = AEE_SUCCESS;
        break;
    }
    qurt_mutex_unlock(&s->lock);
    memcpy(pra[1].buf.pv, &r, sizeof(r));
    return AEE_SUCCESS;
}

static int do_unmap(Session *s, remote_arg *pra) {
    BloodUnmapReq q;
    BloodUnmapRsp r = { .status = AEE_ENOSUCHMAP };
    if (pra[0].buf.nLen < sizeof(q) || pra[1].buf.nLen < sizeof(r)) return AEE_EBADPARM;
    memcpy(&q, pra[0].buf.pv, sizeof(q));
    uint32_t i = q.buf_id & ~BLOOD_REF_MAPPED;
    if (!(q.buf_id & BLOOD_REF_MAPPED) || i >= MAX_MAPS) return AEE_EBADPARM;

    qurt_mutex_lock(&s->lock);
    if (s->map[i].size) {
        r.status = HAP_munmap(s->map[i].va, (int) s->map[i].size);
        if (!r.status) s->map[i].size = 0;
    }
    qurt_mutex_unlock(&s->lock);
    memcpy(pra[1].buf.pv, &r, sizeof(r));
    return AEE_SUCCESS;
}

// FastRPC entry point, named by the module URI. handle64 modules get the handle as the first
// argument (see remote_handle64_invoke in remote.h). open and close carry it in pra instead.
__attribute__((visibility("default")))
int blood_htp_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    Session       *s      = (Session *) (uintptr_t) h;
    const uint32_t method = REMOTE_SCALARS_METHOD(sc);
    const uint32_t shape  = sc & 0x00ffffffu;  // buffer and handle counts
    const uint32_t n_in = REMOTE_SCALARS_INBUFS(sc), n_out = REMOTE_SCALARS_OUTBUFS(sc);

#define SHAPE(in, out, hin, hout) REMOTE_SCALARS_MAKEX(0, 0, in, out, hin, hout)
    switch (method) {
        case M_OPEN:   return shape == SHAPE(2, 0, 0, 1) ? do_open(pra) : AEE_EBADPARM;
        case M_CLOSE:  return shape == SHAPE(0, 0, 1, 0) ? do_close(pra) : AEE_EBADPARM;
        case M_HWINFO: return shape == SHAPE(0, 1, 0, 0) ? do_hwinfo(pra) : AEE_EBADPARM;
        case M_EXEC_OP:
            return s && n_in && n_out && shape == SHAPE(n_in, n_out, 0, 0) ? do_exec(s, n_in, n_out, pra)
                                                                          : AEE_EBADPARM;
        case M_MAP_BUF:   return s && shape == SHAPE(1, 1, 0, 0) ? do_map(s, pra) : AEE_EBADPARM;
        case M_UNMAP_BUF: return s && shape == SHAPE(1, 1, 0, 0) ? do_unmap(s, pra) : AEE_EBADPARM;
        case M_EXEC_BATCH: return s && shape == SHAPE(1, 1, 0, 0) ? do_batch(s, pra) : AEE_EBADPARM;
    }
    return AEE_EUNSUPPORTED;
}
