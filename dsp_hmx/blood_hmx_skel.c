// blood_hmx_skel.c - clean-room FastRPC skel that runs batched GEMM on the HMX unit of a v73 cDSP.
//
// Only Hexagon SDK headers and the DSP's own runtime; no QNN, no ggml. Exports one symbol,
// blood_hmx_skel_handle_invoke(). README.md documents the wire ABI and what was measured.
//
// C[M, N] = A[M, K] * W[K, N], A row-major, W packed (below), C row-major in DDR.
//   i8:  A int8,  W int8, C int32, exact
//   f16: A fp16,  W fp16, C fp32 (HMX rounds each result to fp16, or to about 14 bits with RESIDUAL)
//
// HMX facts used here. The fp16 ones are in Qualcomm's V81 HMX manual (80-N2040-62). The int8 ones and
// the v73 differences are not documented and were measured on an X1E80100:
//  * One multiply takes up to 32 activation croutons of 2 KB, contiguous in VTCM.
//    fp16: 32 rows x 32 inputs. Element (r, k) is halfword (r / 2) * 64 + k * 2 + r % 2.
//    u8:   64 rows x 32 inputs. Element (r, k) is byte (r / 4) * 128 + k * 4 + r % 4.
//  * Weight tiles hold 32 inputs x 32 outputs.
//    fp16, 2 KB: element (k, n) is halfword (k / 2) * 64 + n * 2 + k % 2.
//    i8,   1 KB: element (k, n) is byte (k / 4) * 128 + n * 4 + k % 4.
//  * weight:deep computes 64 outputs, the second 32 into the other accumulator. Its tiles alternate:
//    inputs 0-31 for outputs 0-31, inputs 0-31 for outputs 32-63, inputs 32-63 for outputs 0-31, ...
//  * i8 only reaches its peak rate with weight:deep.
//  * cvt.hf needs bit 1 of its operand on v73, or negative results become 0. The manual calls it reserved.
//  * Bias load ignores the set index in the address, so a sequence of converts reloads the bias.
//  * A u8 x i8 accumulator is an int32. "mxmem(..):after.ub=acc" stores bits 15:8 of
//    acc * (1 + m / 1024) * 2^(e - 16), without rounding or saturation, for a scale word e << 10 | m.
//    So e = 24, 16, 8, 0 gives the four bytes of the accumulator.
//
// Three more operations take W in the byte formats of model files, see "native weight formats".
//
// W is one packed blob, the same for the HMX and the HVX kernels: blocks of 64 outputs, each a run of
// weight:deep tile pairs over all of K. For i8, int32 sums over k of every column follow.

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
#include "qurt_hmx.h"
#include "qurt_hvx.h"
#include "qurt_memory.h"
#include "qurt_mutex.h"
#include "qurt_thread.h"
#include "remote.h"

#if __HVX_ARCH__ != 73 || __HVX_LENGTH__ != 128 || __HMX_ARCH__ != 73
#error "build with -mv73 -mhvx -mhvx-length=128B -mhmx"
#endif

// ---------------------------------------------------------------------------- wire ABI

enum { M_OPEN, M_CLOSE, M_PROBE, M_EXEC, M_MAP_BUF, M_UNMAP_BUF, M_PARAKEET };
enum {
    OP_PING, OP_HMX_I8, OP_HVX_I8, OP_HMX_F16, OP_HVX_F16, OP_DMA,
    OP_HMX_TERN_PULI, OP_HMX_Q8_0, OP_HMX_Q4_K,  // native weight formats
};

#define F_A_CLEAN  1u  // the CPU has not written A since the DSP last synced it
#define F_W_CLEAN  2u
#define F_RESIDUAL 4u  // OP_HMX_F16: a second convert recovers most of what rounding to fp16 loses
#define F_ALL      7u

#define BLOOD_HMX_MAGIC 0x584D4831u  // "1HMX"

typedef struct {
    uint32_t buf, off;
} Ref;

typedef struct {
    uint32_t op, flags;
    uint32_t m, k, n;
    uint32_t reps;     // multiplies every tile this often into the same accumulators (HMX ops)
    uint32_t threads;  // OP_DMA: engines. OP_HVX_*: threads. 0 = all
    uint32_t reserved0;
    Ref      a, w, out;
    uint32_t reserved1[2];
} Req;

typedef struct {
    int32_t  status;  // AEE_*
    uint32_t vtcm_bytes;
    uint64_t us, pcycles;          // the whole op, with cache maintenance and resource locks
    uint64_t macs;                 // useful ones: M * K * N * reps
    uint64_t lock_us;              // acquiring VTCM and HMX, part of us
    uint64_t mul_us, mul_pcycles;  // HMX ops: multiply instructions only
    uint64_t stall_us;             // HMX ops: the HMX thread waited for weights
    uint64_t compute_us;           // from the first packed row to the last stored result
    uint32_t dma_stops, dma_state;         // copies the DMA engine did not finish, and its last status
    uint32_t stuck_line, multiplied, n_slots;             // state of a job that was given up
    uint32_t release_us;                   // giving back HMX and VTCM
    uint16_t loaded[4], stored[4];
    uint64_t hmx_pcycles;                  // HMX ops: multiplies and reading out the accumulators
    uint32_t unpack_us, dma_wait_us;       // native formats: average over the workers
} Rsp;

typedef struct {
    uint32_t magic, arch, n_hvx, vtcm_bytes;
    int32_t  rc_apptype, rc_dcvs, rc_hvx_power, rc_hmx_power;
    int32_t  rc_attr_init, rc_attr_vtcm, rc_attr_hmx, rc_vtcm_ptr, rc_hmx_lock, rc_hmx_unlock, rc_release;
    uint32_t context;  // from HAP_compute_res_acquire, 0 = refused
    uint32_t core_hz, vtcm_page, preemption_rc, qurt_hmx_exported;
    uint32_t reserved[12];
} Probe;

_Static_assert(sizeof(Req) == 64, "abi");
_Static_assert(sizeof(Rsp) == 128, "abi");
_Static_assert(sizeof(Probe) == 128, "abi");

#pragma weak HAP_power_get
#pragma weak qurt_hmx_lock2

// ---------------------------------------------------------------------------- session

#define VLEN     128u
#define MAX_MAPS 16
#define THREADS  4u  // of the packed ops: the FastRPC thread, which drives HMX, and three workers
#define WORKERS  (THREADS - 1)
#define POOL     4u  // the native formats use one more worker
#define STACK    49152u

#define MIB         (1024u * 1024)
#define LOCK_US     300000u  // far less than Windows' limit for a call; other sessions hold VTCM only during a call
#define MAX_ROWS    1024u
#define MAX_SLOTS   16u
#define COLS        64u        // outputs per weight block
#define MAX_K       32768u     // keeps u8 x i8 sums inside int32
#define MAX_N       (MAX_K * 8)

#define LOAD(p)      __atomic_load_n(p, __ATOMIC_ACQUIRE)
#define STORE(p, v)  __atomic_store_n(p, v, __ATOMIC_RELEASE)
#define ADD(p, v)    __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL)
#define INLINE       static inline __attribute__((always_inline))

typedef void (*JobFn)(void *arg, uint32_t tid);

typedef struct {
    // Threads wait for shared state to change by spinning briefly, then sleeping on event. Equal
    // priorities do not share time slices, so a thread that only spins can starve the one it waits for.
    unsigned int  event __attribute__((aligned(VLEN)));
    unsigned int  sleepers;
    unsigned int  job, quit, left;
    unsigned int  stuck;      // source line of the wait that was given up, or 0
    unsigned int  dma_stops;  // copies finished by the CPU because the DMA engine did not
    unsigned int  dma_state;  // what dmpoll said then
    JobFn         fn;
    void         *arg;
    uint32_t      n_workers, n_run;  // workers, and how many take part in this job
    qurt_thread_t tid[POOL];
    void         *stack[POOL];

    unsigned int ctx;        // cacheable compute resource context, or 0
    uint32_t     ctx_bytes;  // its VTCM
    uint8_t     *vtcm;
    Probe        power;

    qurt_mutex_t lock;
    struct {
        uint8_t *va;
        uint32_t size;
    } map[MAX_MAPS];
    uint8_t *words;  // see gemm()
    uint32_t words_bytes;

    HVX_Vector gain_table[4];  // Puli: fp16 gain * 2^(i / 24) in word i
} Session;

// ---------------------------------------------------------------------------- threads

static void notify(Session *s) {
    __atomic_fetch_add(&s->event, 1, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (LOAD(&s->sleepers)) qurt_futex_wake(&s->event, (int) POOL + 1);
}

// A call that never returns makes Windows reset the NPU for every process (a TDR), so no wait inside a job
// may last for ever. The first thread to give up records where, and the others follow it.
#define GIVE_UP_TICKS (19200u * 300)  // 300 ms of the 19.2 MHz timer

static int stuck(Session *s, uint32_t line, uint64_t since) {
    if (LOAD(&s->stuck)) return 1;
    if (HAP_perf_get_qtimer_count() - since < GIVE_UP_TICKS) return 0;
    unsigned int none = 0;
    __atomic_compare_exchange_n(&s->stuck, &none, line, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    notify(s);
    return 1;
}

#define SLEEP_UNLESS(s, cond)                                         \
    do {                                                              \
        unsigned int ev_ = LOAD(&(s)->event);                         \
        __atomic_fetch_add(&(s)->sleepers, 1, __ATOMIC_SEQ_CST);      \
        __atomic_thread_fence(__ATOMIC_SEQ_CST);                      \
        if (!(cond)) qurt_futex_wait(&(s)->event, (int) ev_);         \
        ADD(&(s)->sleepers, -1u);                                     \
    } while (0)

// Between jobs: spin briefly, then sleep.
#define WAIT_IDLE(s, cond)                                            \
    do {                                                              \
        for (uint32_t spin_ = 0; !(cond); spin_++) {                  \
            if (spin_ < 4000) __asm__ volatile("pause(#8)");          \
            else SLEEP_UNLESS(s, cond);                               \
        }                                                             \
    } while (0)

// Inside a job: spin until cond holds or the job is given up. 1 if it holds.
#define WAIT_JOB(s, cond)                                             \
    ({                                                                \
        uint64_t since_ = HAP_perf_get_qtimer_count();                \
        int      ok_    = 1;                                          \
        while (!(cond)) {                                             \
            __asm__ volatile("pause(#8)");                            \
            if (stuck(s, __LINE__, since_)) { ok_ = 0; break; }       \
        }                                                             \
        ok_;                                                          \
    })

static void worker_main(void *arg) {
    Session     *s    = arg;
    uint32_t     tid  = 0;
    unsigned int seen = 0;
    while (s->tid[tid] != qurt_thread_get_id()) {
        if (++tid == POOL) tid = 0;
    }
    for (;;) {
        WAIT_IDLE(s, LOAD(&s->job) != seen);
        seen = LOAD(&s->job);
        if (s->quit) qurt_thread_exit(0);
        // The caller holds VTCM. Blocking here could deadlock with a session that has HVX and waits for VTCM.
        int locked;
        if (tid < s->n_run && WAIT_JOB(s, (locked = qurt_hvx_try_lock(QURT_HVX_MODE_128B)) == QURT_EOK)) {
            s->fn(s->arg, tid + 1);
            qurt_hvx_unlock();
        }
        ADD(&s->left, -1u);
        notify(s);
    }
}

static int pool_start(Session *s) {
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    for (uint32_t i = 0; i < POOL; i++) {
        qurt_thread_attr_t attr;
        if (!(s->stack[i] = memalign(VLEN, STACK))) return AEE_ENOMEMORY;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "blood-hmx");
        qurt_thread_attr_set_stack_addr(&attr, s->stack[i]);
        qurt_thread_attr_set_stack_size(&attr, STACK);
        qurt_thread_attr_set_priority(&attr, (unsigned short) prio);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        if (qurt_thread_create(&s->tid[i], &attr, worker_main, s) != QURT_EOK) {
            free(s->stack[i]);
            return AEE_EFAILED;
        }
        s->n_workers++;
    }
    return AEE_SUCCESS;
}

static void pool_stop(Session *s) {
    int status;
    s->quit = 1;
    ADD(&s->job, 1);
    notify(s);
    for (uint32_t i = 0; i < s->n_workers; i++) {
        qurt_thread_join(s->tid[i], &status);
        free(s->stack[i]);
    }
}

// Runs fn(arg, tid) on the caller, as tid 0, and on `workers` workers.
static void pool_run(Session *s, JobFn fn, void *arg, uint32_t workers) {
    s->stuck = 0;
    s->fn   = fn;
    s->arg  = arg;
    s->n_run = workers;
    s->left = s->n_workers;
    ADD(&s->job, 1);
    notify(s);
    fn(arg, 0);
    // Workers end by themselves within the deadlines. Notify again now and then, in case one still sleeps.
    for (uint32_t spin = 1; LOAD(&s->left); spin++) {
        __asm__ volatile("pause(#8)");
        if (spin % 65536 == 0) notify(s);
    }
}

// ---------------------------------------------------------------------------- power, VTCM, HMX

static void power_vote(void *client, Probe *p) {
    HAP_power_request_t r;
    memset(&r, 0, sizeof(r));
    r.type        = HAP_power_set_apptype;
    r.apptype     = HAP_POWER_COMPUTE_CLIENT_CLASS;
    p->rc_apptype = HAP_power_set(client, &r);

    memset(&r, 0, sizeof(r));
    r.type                    = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = TRUE;
    r.dcvs_v3.dcvs_option     = HAP_DCVS_V2_PERFORMANCE_MODE;
    r.dcvs_v3.set_latency     = TRUE;
    r.dcvs_v3.latency         = 40;
    r.dcvs_v3.set_core_params = TRUE;
    r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_bus_params            = TRUE;
    r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    p->rc_dcvs                         = HAP_power_set(client, &r);

    memset(&r, 0, sizeof(r));
    r.type          = HAP_power_set_HVX;
    r.hvx.power_up  = TRUE;
    p->rc_hvx_power = HAP_power_set(client, &r);

    memset(&r, 0, sizeof(r));
    r.type          = HAP_power_set_HMX;
    r.hmx.power_up  = TRUE;
    p->rc_hmx_power = HAP_power_set(client, &r);
}

static void power_release(void *client) {
    HAP_power_request_t r;
    memset(&r, 0, sizeof(r));
    r.type = HAP_power_set_HMX;
    HAP_power_set(client, &r);
    memset(&r, 0, sizeof(r));
    r.type = HAP_power_set_HVX;
    HAP_power_set(client, &r);
    HAP_power_set_dcvs_v3_init(&r);
    HAP_power_set(client, &r);
    HAP_power_destroy(client);
}

static int resources_drop(Session *s) {
    int rc = s->ctx ? HAP_compute_res_release(s->ctx) : 0;
    s->ctx = s->ctx_bytes = 0;
    return rc;
}

// Reserves at least `bytes` of VTCM as one page, which HMX address ranges must not leave, and HMX with it.
// A full release takes about 100 us for 4 MB and 200 us for 8 MB, so the reservation is a cacheable one that
// lasts until the session closes or needs more. Between calls other sessions can use the same memory.
static int resources_take(Session *s, uint32_t bytes, Probe *p) {
    if (s->ctx_bytes < bytes) {
        compute_res_attr_t attr;
        void              *va   = NULL;
        unsigned int       size = 0;
        resources_drop(s);
        if ((p->rc_attr_init = HAP_compute_res_attr_init(&attr))) return p->rc_attr_init;
        if ((p->rc_attr_vtcm = HAP_compute_res_attr_set_vtcm_param_v2(&attr, bytes, bytes, bytes))) return p->rc_attr_vtcm;
        if ((p->rc_attr_hmx = HAP_compute_res_attr_set_hmx_param(&attr, 1))) return p->rc_attr_hmx;
        int rc = HAP_compute_res_attr_set_cache_mode(&attr, 1);
        if (rc) return rc;
        p->context = s->ctx = HAP_compute_res_acquire(&attr, LOCK_US);
        if (!s->ctx) return AEE_ENOMEMORY;
        p->rc_vtcm_ptr = HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &va, &size);
        if (p->rc_vtcm_ptr || !va || size < bytes) {
            resources_drop(s);
            return p->rc_vtcm_ptr ? p->rc_vtcm_ptr : AEE_ENOMEMORY;
        }
        s->vtcm      = va;
        s->ctx_bytes = p->vtcm_page = size;
    }
    int rc = HAP_compute_res_acquire_cached(s->ctx, LOCK_US);
    if (rc) return rc;
    if ((rc = p->rc_hmx_lock = HAP_compute_res_hmx_lock(s->ctx))) HAP_compute_res_release_cached(s->ctx);
    return rc;
}

static void resources_give(Session *s, Probe *p) {
    p->rc_hmx_unlock = HAP_compute_res_hmx_unlock(s->ctx);
    p->rc_release    = HAP_compute_res_release_cached(s->ctx);
}

// ---------------------------------------------------------------------------- HVX helpers

INLINE HVX_Vector loadu(const void *p) { return *(const HVX_UVector *) p; }
INLINE void       storeu(void *p, HVX_Vector v) { *(HVX_UVector *) p = v; }

// Loads n bytes, 0 < n <= 128, and zeroes the other lanes. Touches no other page.
INLINE HVX_Vector load_part(const void *p, uint32_t n) {
    if (n == VLEN) return loadu(p);
    const uint8_t *b  = p;
    HVX_Vector     lo = *(const HVX_Vector *) ((uintptr_t) b & ~127u);
    HVX_Vector     hi = *(const HVX_Vector *) ((uintptr_t) (b + n - 1) & ~127u);
    return Q6_V_vand_QV(Q6_Q_vsetq_R(n), Q6_V_valign_VVR(hi, lo, (uintptr_t) b));
}

INLINE void prefetch(const void *p, uint32_t bytes) {
    uint32_t lines = (bytes + VLEN - 1) / VLEN;
    Q6_l2fetch_AR((void *) p, (128 << 16) | (128 << 8) | (int) (lines > 255 ? 255 : lines));
}

// ---------------------------------------------------------------------------- user DMA

typedef struct {
    uint32_t next, ctl, src, dst;  // ctl: [23:0] length, 29 source bypasses L2, 30 in order, 31 done
} __attribute__((aligned(32))) DmaDesc;

#define DMA_CTL (1u << 29 | 1u << 30)

typedef struct {
    DmaDesc *tail;
} Dma;

static void dma_push(Dma *q, DmaDesc *d, void *dst, const void *src, uint32_t bytes) {
    *d = (DmaDesc) { .ctl = DMA_CTL | bytes, .src = (uint32_t) src, .dst = (uint32_t) dst };
    __asm__ volatile("" ::: "memory");
    if (q->tail) Q6_dmlink_AA(q->tail, d);
    else Q6_dmstart_A(d);
    q->tail = d;
}

#define DMA_TICKS (19200u * 20)  // 20 ms, far more than any one copy takes

// Waits until the copy is done. 0 if the engine will not finish it.
static int dma_done(Session *s, const volatile uint32_t *ctl) {
    const uint64_t since = HAP_perf_get_qtimer_count();
    while (!(*ctl >> 31)) {
        const uint32_t state = (uint32_t) Q6_R_dmpoll();
        const int      late  = HAP_perf_get_qtimer_count() - since > DMA_TICKS;
        if (((state & 3) != 1 || late) && !(*ctl >> 31)) {  // the engine stopped early, or hangs
            if (late) (void) Q6_R_dmpause();
            ADD(&s->dma_stops, 1);
            s->dma_state = state;
            return 0;
        }
    }
    return 1;
}

static void dma_wait(Session *s, const DmaDesc *d, void *dst, const void *src, uint32_t bytes) {
    if (!dma_done(s, &d->ctl)) memcpy(dst, src, bytes);
}

// A copy of rows with a stride on either side. The descriptor type is in ctl bits 25:24.
typedef struct {
    uint32_t next, ctl, src, dst, reserved;
    uint16_t width, rows, src_stride, dst_stride, src_offset, dst_offset;
} __attribute__((aligned(32))) DmaDesc2;

_Static_assert(sizeof(DmaDesc2) == 32, "hardware layout");

static void dma_push_2d(Dma *q, DmaDesc2 *d, void *dst, const void *src, uint32_t width, uint32_t rows,
                        uint32_t src_stride, uint32_t dst_stride) {
    *d = (DmaDesc2) { .ctl = DMA_CTL | 1u << 24, .src = (uint32_t) src, .dst = (uint32_t) dst, .width = (uint16_t) width,
                      .rows = (uint16_t) rows, .src_stride = (uint16_t) src_stride, .dst_stride = (uint16_t) dst_stride };
    __asm__ volatile("" ::: "memory");
    if (q->tail) Q6_dmlink_AA(q->tail, d);
    else Q6_dmstart_A(d);
    q->tail = (DmaDesc *) d;
}

static void dma_wait_2d(Session *s, const DmaDesc2 *d) {
    if (dma_done(s, &d->ctl)) return;
    for (uint32_t r = 0; r < d->rows; r++) {
        memcpy((uint8_t *) d->dst + (size_t) r * d->dst_stride, (const uint8_t *) d->src + (size_t) r * d->src_stride, d->width);
    }
}

// ---------------------------------------------------------------------------- HMX

#define ACT_BYTES 2048u        // one crouton
#define ACT_RT    0x77Cu       // all rows in one spatial order, input channels 0-31
#define CVT_RT    0x700u
#define DEEP      16u          // croutons per multiply

INLINE void hmx_mul_i8(uint32_t act, uint32_t wei, uint32_t croutons) {
    uint32_t art = ACT_RT | (croutons - 1) << 11, wrt = croutons * 2048 - 1;
    __asm__ volatile("{ activation.ub=mxmem(%0,%1):deep\n weight.b=mxmem(%2,%3):deep }" ::
                     "r"(act), "r"(art), "r"(wei), "r"(wrt) : "memory");
}

INLINE void hmx_mul_f16(uint32_t act, uint32_t wei, uint32_t croutons) {
    uint32_t art = ACT_RT | (croutons - 1) << 11, wrt = croutons * 4096 - 1;
    __asm__ volatile("{ activation.hf=mxmem(%0,%1):deep\n weight.hf=mxmem(%2,%3):deep }" ::
                     "r"(act), "r"(art), "r"(wei), "r"(wrt) : "memory");
}

INLINE void hmx_bias(const void *p) { __asm__ volatile("bias=mxmem2(%0)" :: "r"(p) : "memory"); }

// Bias tables in VTCM, 256 bytes each: scale words of the 32 outputs, then zeros.
static void bias_table(uint8_t *p, uint32_t word) {
    *(HVX_Vector *) p          = Q6_V_vsplat_R((int) word);
    *(HVX_Vector *) (p + VLEN) = Q6_V_vzero();
}

// Stores the accumulators as four byte planes per 32 outputs, 8 tiles, and clears them.
static void hmx_store_i8(uint8_t *out, const uint8_t *bias) {
    for (uint32_t half = 0; half < 2; half++) {
        for (uint32_t i = 0; i < 4; i++, out += ACT_BYTES) {
            hmx_bias(bias + i * 256);
            if (i < 3) __asm__ volatile("mxmem(%0,%1):after:retain.ub=acc" :: "r"(out), "r"(CVT_RT) : "memory");
            else __asm__ volatile("mxmem(%0,%1):after.ub=acc" :: "r"(out), "r"(CVT_RT) : "memory");  // clears, swaps
        }
    }
}

INLINE void hmx_cvt_f16(uint8_t *out, uint32_t ctl) {
    __asm__ volatile("cvt.hf=acc(%0)" :: "r"(ctl) : "memory");
    __asm__ volatile("mxmem(%0,%1)=cvt" :: "r"(out), "r"(CVT_RT) : "memory");
}

#define CVT_RETAIN   1u
#define CVT_SIGNED   2u
#define CVT_FB_BIAS  4u  // output bias = min(previous convert state, bias register)

// Stores the accumulators as one fp16 tile per 32 outputs, or two (-rounded, rest), and clears them.
static void hmx_store_f16(uint8_t *out, const uint8_t *bias, int residual) {
    if (!residual) hmx_bias(bias);
    for (uint32_t half = 0; half < 2; half++) {
        if (residual) {
            hmx_bias(bias + 256);
            hmx_cvt_f16(out, CVT_SIGNED | CVT_RETAIN);
            out += ACT_BYTES;
            hmx_bias(bias + 512);
            hmx_cvt_f16(out, CVT_SIGNED | CVT_FB_BIAS);
        } else {
            hmx_cvt_f16(out, CVT_SIGNED);
        }
        out += ACT_BYTES;
    }
}

// ---------------------------------------------------------------------------- GEMM

typedef struct {
    Session       *s;
    const uint8_t *a, *w;
    const int32_t *wsum;
    uint8_t       *out;
    uint32_t       m, k, n, reps, blocks, block_bytes, threads;
    int            i8, residual;

    uint32_t tile_rows, row_blocks, row_group;  // rows per crouton, croutons over M, rows packed at a time
    uint8_t *bias, *act, *slots, *outs, *words;
    uint32_t n_slots, out_bytes;

    unsigned int next_rows __attribute__((aligned(VLEN)));
    unsigned int rows_left, next_block;
    unsigned int loaded[MAX_SLOTS];  // block + 1 whose weights are in the slot
    unsigned int stored[MAX_SLOTS];  // block + 1 whose results left the slot
    unsigned int multiplied;         // blocks HMX has finished
    int32_t      asum[MAX_ROWS];     // OP_HVX_I8: 128 * the sum of each row of A

    uint64_t mul_ticks, mul_pcycles, hmx_pcycles, stall_ticks;
} Gemm;

// Packs rows r .. r + 3 (i8) or r .. r + 1 (f16) of A into croutons.
static void pack_rows(const Gemm *g, uint32_t r) {
    const uint32_t size = g->i8 ? 1 : 2, group = g->row_group, row = g->k * size;
    uint8_t       *dst  = g->act + (size_t) (r / g->tile_rows) * g->k * 64 + r % g->tile_rows / group * VLEN;
    const uint8_t *src[4];
    uint32_t       have = g->m - r < group ? g->m - r : group;
    for (uint32_t i = 0; i < 4; i++) src[i] = i < have ? g->a + (size_t) (r + i) * row : NULL;
    const HVX_Vector flip = Q6_Vb_vsplat_R(0x80);
    for (uint32_t i = 0; i < row; i += VLEN) {
        const uint32_t left = row - i < VLEN ? row - i : VLEN;
        HVX_Vector     v[4], o[4];
        if (i % 4096 == 0) {
            for (uint32_t j = 0; j < have; j++) prefetch(src[j] + i, row - i < 8192 ? row - i : 8192);
        }
        for (uint32_t j = 0; j < 4; j++) v[j] = src[j] ? load_part(src[j] + i, left) : Q6_V_vzero();
        uint32_t tiles;
        if (g->i8) {
            HVX_VectorPair e = Q6_W_vshuff_VVR(v[2], v[0], -1), f = Q6_W_vshuff_VVR(v[3], v[1], -1);
            HVX_VectorPair x = Q6_W_vshuff_VVR(Q6_V_lo_W(f), Q6_V_lo_W(e), -1);
            HVX_VectorPair y = Q6_W_vshuff_VVR(Q6_V_hi_W(f), Q6_V_hi_W(e), -1);
            o[0] = Q6_V_vxor_VV(Q6_V_lo_W(x), flip), o[1] = Q6_V_vxor_VV(Q6_V_hi_W(x), flip);
            o[2] = Q6_V_vxor_VV(Q6_V_lo_W(y), flip), o[3] = Q6_V_vxor_VV(Q6_V_hi_W(y), flip);
            tiles = left / 32;
        } else {
            HVX_VectorPair x = Q6_W_vshuff_VVR(v[1], v[0], -2);
            o[0] = Q6_V_lo_W(x), o[1] = Q6_V_hi_W(x), o[2] = o[3] = o[0];
            tiles = left / 64;
        }
        for (uint32_t j = 0; j < tiles; j++, dst += ACT_BYTES) *(HVX_Vector *) dst = o[j];
    }
}

INLINE HVX_Vector sf_qf(HVX_Vector v) { return Q6_Vsf_equals_Vqf32(v); }

// Moves one block of results from byte or fp16 tiles to rows of C.
static void unpack(const Gemm *g, uint32_t block, const uint8_t *t) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00), minus = Q6_Vh_vsplat_R(0xBC00);
    const uint32_t   tiles = g->i8 ? 4 : g->residual ? 2 : 1;  // per 32 outputs
    HVX_Vector       fix[2];
    if (g->i8) {  // A was stored as A + 128
        for (uint32_t h = 0; h < 2; h++) {
            uint32_t w[32] __attribute__((aligned(VLEN)));
            for (uint32_t i = 0; i < 32; i++) w[i] = (uint32_t) g->wsum[block * COLS + h * 32 + i] * 128 * g->reps;
            fix[h] = *(const HVX_Vector *) w;
        }
    }
    for (uint32_t rb = 0; rb < g->row_blocks; rb++) {
        for (uint32_t h = 0; h < 2; h++, t += tiles * ACT_BYTES) {
            uint8_t *c = g->out + ((size_t) rb * g->tile_rows * g->n + block * COLS + h * 32) * 4;
            for (uint32_t r = 0; r < g->tile_rows; r += g->row_group) {
                const HVX_Vector *p = (const HVX_Vector *) (t + r / g->row_group * VLEN);
                const uint32_t    at = rb * g->tile_rows + r;
                HVX_Vector        o[4];
                if (at >= g->m) break;
                if (g->i8) {
                    const HVX_Vector b0 = p[0], b1 = p[ACT_BYTES / VLEN], b2 = p[2 * ACT_BYTES / VLEN], b3 = p[3 * ACT_BYTES / VLEN];
                    const HVX_Vector e01 = Q6_Vb_vshuffe_VbVb(b1, b0), o01 = Q6_Vb_vshuffo_VbVb(b1, b0);
                    const HVX_Vector e23 = Q6_Vb_vshuffe_VbVb(b3, b2), o23 = Q6_Vb_vshuffo_VbVb(b3, b2);
                    o[0] = Q6_Vw_vsub_VwVw(Q6_Vh_vshuffe_VhVh(e23, e01), fix[h]);
                    o[1] = Q6_Vw_vsub_VwVw(Q6_Vh_vshuffe_VhVh(o23, o01), fix[h]);
                    o[2] = Q6_Vw_vsub_VwVw(Q6_Vh_vshuffo_VhVh(e23, e01), fix[h]);
                    o[3] = Q6_Vw_vsub_VwVw(Q6_Vh_vshuffo_VhVh(o23, o01), fix[h]);
                } else {
                    HVX_VectorPair x = Q6_Wqf32_vmpy_VhfVhf(p[0], g->residual ? minus : one);
                    o[0] = Q6_V_lo_W(x), o[1] = Q6_V_hi_W(x);
                    if (g->residual) {
                        HVX_VectorPair y = Q6_Wqf32_vmpy_VhfVhf(p[ACT_BYTES / VLEN], one);
                        o[0] = Q6_Vqf32_vadd_Vqf32Vqf32(o[0], Q6_V_lo_W(y));
                        o[1] = Q6_Vqf32_vadd_Vqf32Vqf32(o[1], Q6_V_hi_W(y));
                    }
                    o[0] = sf_qf(o[0]), o[1] = sf_qf(o[1]);
                }
                for (uint32_t i = 0; i < g->row_group && at + i < g->m; i++) storeu(c + (size_t) (r + i) * g->n * 4, o[i]);
            }
        }
    }
}

// The HMX thread: every block of weights against every row block of A.
static void hmx_multiply(Gemm *g) {
    const uint32_t croutons = g->k / 32, wei_step = g->i8 ? 2048 : 4096;
    for (uint32_t b = 0; b < g->blocks; b++) {
        const uint32_t slot = b % g->n_slots;
        uint64_t       t0   = HAP_perf_get_qtimer_count();
        if (!WAIT_JOB(g->s, LOAD(&g->loaded[slot]) == b + 1 && (b < g->n_slots || LOAD(&g->stored[slot]) == b + 1 - g->n_slots))) return;
        g->stall_ticks += HAP_perf_get_qtimer_count() - t0;
        const uint32_t wei = (uint32_t) (g->slots + (size_t) slot * g->block_bytes);
        uint8_t       *out = g->outs + (size_t) slot * g->out_bytes;
        const uint64_t c0  = HAP_perf_get_pcycles();
        for (uint32_t rb = 0; rb < g->row_blocks; rb++) {
            const uint32_t act = (uint32_t) (g->act + (size_t) rb * g->k * 64);
            uint64_t       t = HAP_perf_get_qtimer_count(), c = HAP_perf_get_pcycles();
            for (uint32_t rep = 0; rep < g->reps; rep++) {
                for (uint32_t i = 0; i < croutons; i += DEEP) {
                    const uint32_t d = croutons - i < DEEP ? croutons - i : DEEP;
                    if (g->i8) hmx_mul_i8(act + i * ACT_BYTES, wei + i * wei_step, d);
                    else hmx_mul_f16(act + i * ACT_BYTES, wei + i * wei_step, d);
                }
            }
            g->mul_pcycles += HAP_perf_get_pcycles() - c;
            g->mul_ticks += HAP_perf_get_qtimer_count() - t;
            uint8_t *o = out + rb * (g->out_bytes / g->row_blocks);
            if (g->i8) hmx_store_i8(o, g->bias);
            else hmx_store_f16(o, g->bias, g->residual);
        }
        // A load from the last tile completes the HMX stores before other threads look.
        (void) *(volatile uint8_t *) (out + g->out_bytes - 1);
        g->hmx_pcycles += HAP_perf_get_pcycles() - c0;
        STORE(&g->multiplied, b + 1);
        notify(g->s);
    }
}

// Workers fetch weights with their own DMA engines and store results. Worker i has the blocks
// i, i + WORKERS, .... HMX takes the blocks in order.
static void hmx_job(void *arg, uint32_t tid) {
    Gemm     *g = arg;
    Dma       q = { NULL };
    DmaDesc   desc[2];
    uint32_t  b = tid - 1, turn = 0;

#define SLOT(b) (g->slots + (size_t) ((b) % g->n_slots) * g->block_bytes)
#define SRC(b)  (g->w + (size_t) (b) * g->block_bytes)
#define FREE(b) (LOAD(&g->multiplied) + g->n_slots > (b))  // HMX has left the slot of block b
#define FETCH(b, d) dma_push(&q, &desc[d], SLOT(b), SRC(b), g->block_bytes)
    int fetching = tid && b < g->blocks && b < g->n_slots;
    if (fetching) FETCH(b, 0);

    for (uint32_t r; (r = ADD(&g->next_rows, g->row_group)) < g->m;) {
        pack_rows(g, r);
        if (ADD(&g->rows_left, -1u) == 1) notify(g->s);
    }
    if (!tid) {
        if (WAIT_JOB(g->s, LOAD(&g->rows_left) == 0)) hmx_multiply(g);
        return;
    }
    for (; b < g->blocks; b += WORKERS, turn ^= 1) {
        const uint32_t ahead = b + WORKERS;
        if (!fetching) {
            if (!WAIT_JOB(g->s, FREE(b))) break;
            FETCH(b, turn);
        }
        dma_wait(g->s, &desc[turn], SLOT(b), SRC(b), g->block_bytes);
        STORE(&g->loaded[b % g->n_slots], b + 1);
        notify(g->s);
        if (!WAIT_JOB(g->s, LOAD(&g->multiplied) > b)) break;
        fetching = ahead < g->blocks && FREE(ahead);
        if (fetching) FETCH(ahead, turn ^ 1);  // runs while this thread stores results
        unpack(g, b, g->outs + (size_t) (b % g->n_slots) * g->out_bytes);
        STORE(&g->stored[b % g->n_slots], b + 1);
        notify(g->s);
    }
    if (q.tail) (void) Q6_R_dmwait();
#undef FETCH
#undef FREE
#undef SRC
#undef SLOT
}

// ---- HVX-only kernels over the same packed weights, streamed by the same DMA

#define HVX_ROWS 8u  // rows of A per pass

// A in the order the kernels read it: for each group of HVX_ROWS rows, for each word of a row, the
// words of all rows of the group.
static void pack_words(Gemm *g, uint32_t r) {
    const uint32_t row = g->k * (g->i8 ? 1 : 2);
    uint8_t       *dst = g->words + (size_t) r * row;
    HVX_Vector     v[8], sum[8];
    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    for (uint32_t j = 0; j < 8; j++) sum[j] = Q6_V_vzero();
    for (uint32_t i = 0; i < row; i += VLEN) {
        const uint32_t left = row - i < VLEN ? row - i : VLEN;
        for (uint32_t j = 0; j < 8; j++) v[j] = r + j < g->m ? load_part(g->a + (size_t) (r + j) * row + i, left) : Q6_V_vzero();
        for (uint32_t j = 0; g->i8 && j < 8; j++) sum[j] = Q6_Vw_vrmpyacc_VwVbVb(sum[j], v[j], ones);
        for (uint32_t round = 0; round < 3; round++) {  // perfect shuffles
            HVX_Vector o[8];
            for (uint32_t j = 0; j < 4; j++) {
                HVX_VectorPair x = Q6_W_vshuff_VVR(v[j + 4], v[j], -4);
                o[2 * j] = Q6_V_lo_W(x), o[2 * j + 1] = Q6_V_hi_W(x);
            }
            memcpy(v, o, sizeof(v));
        }
        for (uint32_t j = 0; j < left / 16; j++, dst += VLEN) *(HVX_Vector *) dst = v[j];
    }
    for (uint32_t j = 0; g->i8 && j < 8 && r + j < g->m; j++) {
        for (int x = 64; x >= 4; x >>= 1) sum[j] = Q6_Vw_vadd_VwVw(sum[j], Q6_V_vror_VR(sum[j], x));
        g->asum[r + j] = Q6_R_vextract_VR(sum[j], 0) * 128;
    }
}

// C[8, 64] of int32. Weights become unsigned so that vrmpy can take A from a scalar register.
static void hvx_rows_i8(HVX_Vector acc[8][2], const uint8_t *w, const int32_t *a, uint32_t k) {
    const HVX_Vector flip = Q6_Vb_vsplat_R(0x80);
    HVX_Vector       x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2, y3, y4, y5, y6, y7;
    x0 = x1 = x2 = x3 = x4 = x5 = x6 = x7 = y0 = y1 = y2 = y3 = y4 = y5 = y6 = y7 = Q6_V_vzero();
    for (uint32_t t = 0; t < k / 32; t++, w += 2048) {
        const HVX_Vector *p = (const HVX_Vector *) w;
        for (uint32_t i = 0; i < 8; i++, a += 8) {
            const HVX_Vector u = Q6_V_vxor_VV(p[i], flip), v = Q6_V_vxor_VV(p[i + 8], flip);
            Q6_dcfetch_A((void *) (a + 32));
#define STEP(r) x##r = Q6_Vw_vrmpyacc_VwVubRb(x##r, u, a[r]), y##r = Q6_Vw_vrmpyacc_VwVubRb(y##r, v, a[r])
            STEP(0); STEP(1); STEP(2); STEP(3); STEP(4); STEP(5); STEP(6); STEP(7);
#undef STEP
        }
    }
#define KEEP(r) acc[r][0] = x##r, acc[r][1] = y##r
    KEEP(0); KEEP(1); KEEP(2); KEEP(3); KEEP(4); KEEP(5); KEEP(6); KEEP(7);
#undef KEEP
}

// C[8, 64] of fp32, summed in qf32. (vdmpy sf += hf * hf would take one instruction instead of three, but
// gave wrong results on the X1E80100.)
static void hvx_rows_f16(HVX_Vector acc[8][2], const uint8_t *w, const int32_t *a, uint32_t k) {
    HVX_Vector x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2, y3, y4, y5, y6, y7;
    x0 = x1 = x2 = x3 = x4 = x5 = x6 = x7 = y0 = y1 = y2 = y3 = y4 = y5 = y6 = y7 = Q6_V_vzero();
    for (uint32_t t = 0; t < k / 32; t++, w += 4096) {
        const HVX_Vector *p = (const HVX_Vector *) w;
        for (uint32_t i = 0; i < 16; i++, a += 8) {
            const HVX_Vector u = p[i], v = p[i + 16];
            Q6_dcfetch_A((void *) (a + 32));
#define ADD2(x, m) Q6_Vqf32_vadd_Vqf32Vqf32(x, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(m), Q6_V_hi_W(m)))
#define STEP(r)                                                                             \
    do {                                                                                    \
        const HVX_Vector     z = Q6_V_vsplat_R(a[r]);                                       \
        const HVX_VectorPair e = Q6_Wqf32_vmpy_VhfVhf(u, z), f = Q6_Wqf32_vmpy_VhfVhf(v, z); \
        x##r = ADD2(x##r, e), y##r = ADD2(y##r, f);                                         \
    } while (0)
            STEP(0); STEP(1); STEP(2); STEP(3); STEP(4); STEP(5); STEP(6); STEP(7);
#undef STEP
#undef ADD2
        }
    }
#define KEEP(r) acc[r][0] = sf_qf(x##r), acc[r][1] = sf_qf(y##r)
    KEEP(0); KEEP(1); KEEP(2); KEEP(3); KEEP(4); KEEP(5); KEEP(6); KEEP(7);
#undef KEEP
}

#define HVX_SLOTS 2u

static void hvx_job(void *arg, uint32_t tid) {
    Gemm    *g = arg;
    Dma      q = { NULL };
    DmaDesc  desc[HVX_SLOTS];
    uint32_t block[HVX_SLOTS];
    if (tid >= g->threads) return;
#define SLOT(i) (g->slots + (size_t) (tid * HVX_SLOTS + (i)) * g->block_bytes)
#define SRC(i)  (g->w + (size_t) block[i] * g->block_bytes)
#define FETCH(i)                                                                            \
    do {                                                                                    \
        block[i] = ADD(&g->next_block, 1);                                                  \
        if (block[i] < g->blocks) dma_push(&q, &desc[i], SLOT(i), SRC(i), g->block_bytes);  \
    } while (0)
    for (uint32_t i = 0; i < HVX_SLOTS; i++) FETCH(i);
    for (uint32_t r; (r = ADD(&g->next_rows, HVX_ROWS)) < g->m;) {
        pack_words(g, r);
        if (ADD(&g->rows_left, -1u) == 1) notify(g->s);
    }
    if (!WAIT_JOB(g->s, LOAD(&g->rows_left) == 0)) return;
    for (uint32_t i = 0; block[i] < g->blocks; i = (i + 1) % HVX_SLOTS) {
        const uint32_t b = block[i];
        dma_wait(g->s, &desc[i], SLOT(i), SRC(i), g->block_bytes);
        for (uint32_t r = 0; r < g->m; r += HVX_ROWS) {
            HVX_Vector     acc[8][2];
            const uint32_t pass = g->k * (g->i8 ? 1 : 2) * HVX_ROWS;
            const int32_t *a = (const int32_t *) (g->words + (size_t) (r / HVX_ROWS) * pass);
            Q6_l2fetch_AP((void *) a, (uint64_t) VLEN << 32 | VLEN << 16 | pass / VLEN);
            (g->i8 ? hvx_rows_i8 : hvx_rows_f16)(acc, SLOT(i), a, g->k);
            for (uint32_t j = 0; j < HVX_ROWS && r + j < g->m; j++) {
                uint8_t *c = g->out + ((size_t) (r + j) * g->n + b * COLS) * 4;
                if (g->i8) {  // W was used as W + 128
                    const HVX_Vector fix = Q6_V_vsplat_R(g->asum[r + j]);
                    acc[j][0] = Q6_Vw_vsub_VwVw(acc[j][0], fix), acc[j][1] = Q6_Vw_vsub_VwVw(acc[j][1], fix);
                }
                storeu(c, acc[j][0]), storeu(c + VLEN, acc[j][1]);
            }
        }
        FETCH(i);
    }
    if (q.tail) (void) Q6_R_dmwait();
#undef FETCH
#undef SRC
#undef SLOT
}

// ---- DDR to VTCM copy rate: block_bytes per descriptor, two descriptors in flight per engine

static void dma_job(void *arg, uint32_t tid) {
    Gemm    *g = arg;
    Dma      q = { NULL };
    DmaDesc  desc[HVX_SLOTS];
    uint32_t block[HVX_SLOTS];
    if (tid >= g->threads) return;
#define SLOT(i) (g->slots + (size_t) (tid * HVX_SLOTS + (i)) * g->block_bytes)
#define SRC(i)  (g->w + (size_t) block[i] * g->block_bytes)
#define FETCH(i)                                                                            \
    do {                                                                                    \
        block[i] = ADD(&g->next_block, 1);                                                  \
        if (block[i] < g->blocks) dma_push(&q, &desc[i], SLOT(i), SRC(i), g->block_bytes);  \
    } while (0)
    for (uint32_t i = 0; i < HVX_SLOTS; i++) FETCH(i);
    for (uint32_t i = 0; block[i] < g->blocks; i = (i + 1) % HVX_SLOTS) {
        dma_wait(g->s, &desc[i], SLOT(i), SRC(i), g->block_bytes);
        FETCH(i);
    }
    if (q.tail) (void) Q6_R_dmwait();
#undef FETCH
#undef SRC
#undef SLOT
}

static uint32_t up(uint32_t x, uint32_t to) { return (x + to - 1) / to * to; }

// IEEE fp16 bits of 1 / reps, for a power of two up to 2^14.
static uint32_t half_inverse(uint32_t reps) { return (15 - (31 - (uint32_t) __builtin_clz(reps))) << 10; }

static int gemm(Session *s, Gemm *g, uint32_t op, Rsp *rsp) {
    const int hmx = op == OP_HMX_I8 || op == OP_HMX_F16;
    Probe     p;
    memset(&p, 0, sizeof(p));

    g->tile_rows  = g->i8 ? 64 : 32;
    g->row_group  = hmx ? (g->i8 ? 4 : 2) : HVX_ROWS;
    g->row_blocks = (g->m + g->tile_rows - 1) / g->tile_rows;
    g->rows_left  = op == OP_DMA ? 0 : (g->m + g->row_group - 1) / g->row_group;
    g->out_bytes  = hmx ? g->row_blocks * 2 * (g->i8 ? 4 : g->residual ? 2 : 1) * ACT_BYTES : 0;
    const uint32_t row = g->k * (g->i8 ? 1 : 2);
    const uint32_t act = hmx ? g->row_blocks * g->k * 64 : 0;

    // The HVX kernels read A one word at a time. VTCM is uncached for that, so their copy is on the heap.
    if (op == OP_HVX_I8 || op == OP_HVX_F16) {
        const uint32_t bytes = up(g->m, HVX_ROWS) * row;
        if (bytes > s->words_bytes) {
            free(s->words);
            s->words       = memalign(VLEN, bytes);
            s->words_bytes = s->words ? bytes : 0;
        }
        if (!s->words) return AEE_ENOMEMORY;
        g->words = s->words;
    }

    // Weight slots: enough to keep every engine busy, in 4 MB if they fit, or else 8 MB.
    const uint32_t fixed = up(4096 + act, ACT_BYTES), each = g->block_bytes + g->out_bytes;
    const uint32_t want  = hmx ? 2 * WORKERS : g->threads * HVX_SLOTS, least = hmx ? 2 : want;
    uint32_t       vtcm  = 4 * MIB;
    if (fixed + (uint64_t) want * each > vtcm) vtcm = 8 * MIB;
    if (fixed + (uint64_t) least * each > vtcm) return AEE_ENOMEMORY;
    g->n_slots = (vtcm - fixed) / each < want ? (vtcm - fixed) / each : want;
    if (g->n_slots > g->blocks && hmx) g->n_slots = g->blocks;

    uint64_t t0 = HAP_perf_get_time_us();
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) return AEE_EFAILED;  // before VTCM, as every session does
    int rc = resources_take(s, vtcm, &p);
    rsp->lock_us    = HAP_perf_get_time_us() - t0;
    rsp->vtcm_bytes = vtcm;
    if (rc) {
        qurt_hvx_unlock();
        return rc;
    }
    g->bias  = s->vtcm;
    g->act   = s->vtcm + 4096;
    g->slots = s->vtcm + fixed;
    g->outs  = g->slots + (size_t) g->n_slots * g->block_bytes;
    if (op == OP_HMX_I8) {
        for (uint32_t i = 0; i < 4; i++) bias_table(g->bias + i * 256, (24 - 8 * i) << 10);
    } else if (op == OP_HMX_F16) {
        const uint32_t scale = half_inverse(g->reps);
        bias_table(g->bias, scale);
        bias_table(g->bias + 256, scale | 0x8000);
        bias_table(g->bias + 512, scale | 0x7C00u << 16);  // min(feedback, +inf) = feedback
    }
    t0 = HAP_perf_get_time_us();
    pool_run(s, op == OP_DMA ? dma_job : hmx ? hmx_job : hvx_job, g, WORKERS);
    rsp->compute_us = HAP_perf_get_time_us() - t0;
    t0 = HAP_perf_get_time_us();
    resources_give(s, &p);
    rsp->release_us = (uint32_t) (HAP_perf_get_time_us() - t0);
    qurt_hvx_unlock();
    rsp->mul_us      = HAP_perf_qtimer_count_to_us(g->mul_ticks);
    rsp->mul_pcycles = g->mul_pcycles;
    rsp->hmx_pcycles = g->hmx_pcycles;
    rsp->stall_us    = HAP_perf_qtimer_count_to_us(g->stall_ticks);
    rsp->dma_stops = s->dma_stops, rsp->dma_state = s->dma_state;
    s->dma_stops = 0;
    if (s->stuck) {
        rsp->stuck_line = s->stuck, rsp->multiplied = g->multiplied, rsp->n_slots = g->n_slots;
        for (uint32_t i = 0; i < 4; i++) rsp->loaded[i] = (uint16_t) g->loaded[i], rsp->stored[i] = (uint16_t) g->stored[i];
        return AEE_EEXPIRED;
    }
    return p.rc_hmx_unlock ? p.rc_hmx_unlock : p.rc_release;
}

// ---------------------------------------------------------------------------- native weight formats
//
// y[B, N] = x[B, K] * W^T for weights as model files hold them, read from DDR once for all B tokens.
//
// Four workers each take every fourth block of 64 outputs. DMA brings its rows to VTCM, HVX turns them into fp16
// weight:deep tiles with the exact scale in every weight, HMX multiplies, and the same worker adds the results to
// y in fp32. If K is too long for the tiles to fit, a block is done in chunks of K, whose results are added up.
//
// Why fp16 and not int8: the scales change every 128 (Puli) or 32 (Q8_0, Q4_K) weights of a row, and int8 weights
// would need the accumulators read out, scaled and added that often. For 64 tokens and 64 outputs a readout takes
// about 220 cycles; int8 multiplies 128 inputs in 32, and fp16 in 128.

#define NATIVE_WORKERS 4u
#define SLOTS          2u    // tiles and results per worker: one for HMX, one to fill
#define RAWS           2u    // DMA buffers per worker
#define CHUNK_STEP     512u  // chunks of K are multiples of this
#define TEMP_FIXED     192u  // vectors of VTCM the unpackers use, besides 4 per unit
#define FP16_MAX       65504.0f

typedef struct {
    unsigned int ready, done;  // pieces unpacked by the worker, and multiplied by HMX
} __attribute__((aligned(VLEN))) Progress;

typedef struct {
    Session       *s;
    uint32_t       op, m, k, n;
    const float   *x;
    float         *y;
    const uint8_t *w, *gains, *scales, *rows;  // the last three: Puli only
    uint32_t       unit;                       // weights of a row that are unpacked at a time
    uint32_t       unit_bytes, row_bytes;

    uint32_t row_blocks, padded;            // croutons over the tokens, K rounded up to units
    uint32_t blocks, chunks, chunk;         // of 64 outputs, of K, and weights per chunk
    uint32_t raw_stride, raw_bytes, tile_bytes, result_bytes, sum_bytes, temp_bytes, area_bytes;
    uint8_t *bias, *act, *areas;
    float    out_scale;  // undoes the scale of the HMX conversion

    unsigned int next_rows __attribute__((aligned(VLEN)));
    unsigned int rows_left;
    Progress     progress[NATIVE_WORKERS];
    float        token[MAX_ROWS + 3];  // scale of each token's x

    int32_t      row_at[32] __attribute__((aligned(VLEN)));  // offset of each row in a DMA buffer

    uint64_t mul_ticks, mul_pcycles, hmx_pcycles, stall_ticks;
    unsigned int unpack_us, dma_us;  // summed over the workers
} Native;

INLINE HVX_Vector mul_sf(HVX_Vector a, HVX_Vector b) { return sf_qf(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
INLINE HVX_Vector sf_w(HVX_Vector v) { return __builtin_HEXAGON_V6_vconv_sf_w_128B(v); }
INLINE HVX_Vector splat_sf(float x) {
    union { float f; int32_t i; } u = { .f = x };
    return Q6_V_vsplat_R(u.i);
}

// The integer part of each fp32 lane, modulo 2^16, in both halves of the lane.
INLINE HVX_Vector twice_floor(HVX_Vector sf) {
    const HVX_Vector w = __builtin_HEXAGON_V6_vconv_w_sf_128B(sf);  // truncates
    return Q6_Vh_vshuffe_VhVh(w, w);
}

// The same for the nearest integer.
INLINE HVX_Vector twice_near(HVX_Vector sf) {
    const HVX_Vector half = Q6_V_vor_VV(splat_sf(0.5f), Q6_V_vand_VV(sf, Q6_V_vsplat_R(0x80000000)));
    return twice_floor(sf_qf(Q6_Vqf32_vadd_VsfVsf(sf, half)));
}

// fp32 of the fp16 number in the low half of each lane, subnormals included.
INLINE HVX_Vector sf_low_hf(HVX_Vector h) {
    const HVX_Vector size   = Q6_V_vand_VV(h, Q6_V_vsplat_R(0x7fff));
    const HVX_Vector sign   = Q6_Vw_vasl_VwR(Q6_V_vand_VV(h, Q6_V_vsplat_R(0x8000)), 16);
    const HVX_Vector normal = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(size, 13), Q6_V_vsplat_R(112 << 23));
    const HVX_Vector small  = Q6_Vw_vsub_VwVw(sf_w(size), Q6_V_vsplat_R(24 << 23));
    HVX_Vector       r      = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x400), size), small, normal);
    r = Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(size, Q6_V_vzero()), r);
    return Q6_V_vor_VV(r, sign);
}

// ---- tokens

// The order of the inputs within a tile is free, as long as x and the weights agree. Each format has the one its
// unpacker produces with the least work. Reorders 64 inputs, one per word lane.
INLINE HVX_VectorPair reorder(uint32_t op, HVX_Vector a, HVX_Vector b) {
    // Swaps two bits of the lane number: 0 and 3 for Puli, so neighbours in a tile are inputs i and i + 8, else 0
    // and 1, so they are i and i + 2.
    const int bit = op == OP_HMX_TERN_PULI ? 32 : 8;
    if (op == OP_HMX_Q8_0) a = Q6_V_vror_VR(a, VLEN - 8);  // inputs 30, 31, 0, 1, ... 29
    const HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, bit | 4);
    return Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), 4);
}

// Packs tokens r and r + 1 into fp16 croutons. A power of two brings the largest |x| of each into [0.5, 1).
static void pack_tokens(Native *t, uint32_t r) {
    const HVX_Vector size = Q6_V_vsplat_R(0x7fffffff);
    const uint32_t   have = t->m - r < 2 ? 1 : 2, bytes = t->k * 4;
    const uint8_t   *x[2] = { (const uint8_t *) t->x + (size_t) r * bytes, (const uint8_t *) t->x + (size_t) (r + have - 1) * bytes };
    HVX_Vector       scale[2];
    for (uint32_t j = 0; j < 2; j++) {
        HVX_Vector top = Q6_V_vzero();
        for (uint32_t i = 0; i < bytes; i += VLEN) {
            if (i % 8192 == 0) prefetch(x[j] + i, bytes - i < 16384 ? bytes - i : 16384);
            top = Q6_Vw_vmax_VwVw(top, Q6_V_vand_VV(load_part(x[j] + i, VLEN), size));
        }
        for (int s = 4; s < (int) VLEN; s *= 2) top = Q6_Vw_vmax_VwVw(top, Q6_V_vror_VR(top, s));
        uint32_t e = (uint32_t) Q6_R_vextract_VR(top, 0) >> 23;
        if (e < 1 || e > 252) e = 126;  // zero, or not finite
        union { uint32_t i; float f; } up = { .i = (e + 1) << 23 };
        if (j < have) t->token[r + j] = up.f;
        scale[j] = Q6_V_vsplat_R((int) ((253 - e) << 23));
    }
    uint8_t *dst = t->act + (size_t) (r / 32) * t->padded * 64 + r % 32 / 2 * VLEN;
    for (uint32_t i = 0; i < bytes; i += 2 * VLEN, dst += 2 * ACT_BYTES) {
        HVX_Vector h[2] = { Q6_V_vzero(), Q6_V_vzero() };
        for (uint32_t j = 0; j < 2 && i + j * VLEN < bytes; j++) {
            const HVX_Vector a = Q6_Vqf32_vmpy_VsfVsf(loadu(x[0] + i + j * VLEN), scale[0]);
            const HVX_Vector b = Q6_Vqf32_vmpy_VsfVsf(loadu(x[1] + i + j * VLEN), scale[1]);
            h[j] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(b, a));
        }
        const HVX_VectorPair p = reorder(t->op, h[0], h[1]);
        *(HVX_Vector *) dst = Q6_V_lo_W(p), *(HVX_Vector *) (dst + ACT_BYTES) = Q6_V_hi_W(p);
    }
    for (uint32_t k = up(t->k, 64); k < t->padded; k += 32, dst += ACT_BYTES) *(HVX_Vector *) dst = Q6_V_vzero();
}

// ---- weights. Each unpacker writes 32 outputs of one chunk: tile vector (c, half) holds inputs c and c + 1, c even,
// in the order of reorder().

INLINE HVX_Vector *tile_at(uint8_t *tiles, uint32_t half, uint32_t c) {
    return (HVX_Vector *) (tiles + (size_t) (c / 32 * 2 + half) * 2048 + c % 32 / 2 * VLEN);
}

// Turns 32 rows of 32 words, `stride` apart in VTCM, into one vector per word. `mid` is for its own use.
static __attribute__((noinline)) void transpose(HVX_Vector *restrict out, const uint8_t *in, uint32_t stride, HVX_Vector *restrict mid) {
    for (uint32_t i = 0; i < 4; i++) {
        HVX_Vector v[8];
        for (uint32_t j = 0; j < 8; j++) v[j] = *(const HVX_Vector *) (in + (size_t) (i + 4 * j) * stride);
        for (uint32_t round = 0; round < 3; round++) {
            HVX_Vector o[8];
            for (uint32_t j = 0; j < 4; j++) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(v[j + 4], v[j], -4);
                o[2 * j] = Q6_V_lo_W(p), o[2 * j + 1] = Q6_V_hi_W(p);
            }
            for (uint32_t j = 0; j < 8; j++) v[j] = o[j];
        }
        for (uint32_t j = 0; j < 8; j++) mid[4 * j + i] = v[j];
    }
    for (uint32_t j = 0; j < 8; j++, mid += 4, out += 4) {
        const HVX_VectorPair a = Q6_W_vshuff_VVR(mid[2], mid[0], -4), b = Q6_W_vshuff_VVR(mid[3], mid[1], -4);
        const HVX_VectorPair c = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4), d = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -4);
        out[0] = Q6_V_lo_W(c), out[1] = Q6_V_hi_W(c), out[2] = Q6_V_lo_W(d), out[3] = Q6_V_hi_W(d);
    }
}

// transpose() for up to 32 rows of cached memory, any distance apart. `temp` has room for 64 vectors.
static void transpose_cached(HVX_Vector *out, const uint8_t *p, uint32_t stride, uint32_t bytes, uint32_t rows, HVX_Vector *temp) {
    for (uint32_t r = 0; r < 32; r++) temp[r] = r < rows ? load_part(p + (size_t) r * stride, bytes) : Q6_V_vzero();
    transpose(out, (const uint8_t *) temp, VLEN, temp + 32);
}

// ---- Puli: weight = trit * gain * 2^((scale - 128) / 24). A word of trits has one gain, 8 words have one scale.

// Tiles from 32 words of codes. A code is a trit's size in its low bit and its sign in the high one. In `codes` the signs
// have moved, so that a rotation by 2i leaves code i in the low half of a lane and code i + 8 in the high half, each with its
// size in bit 0 and its sign in bit 15: 0, 1 or 0x8001. `sizes` are odd, so size * 0x8001 mod 2^16 is size with the sign set.
//
// Assembly, because the compiler does not pipeline loops of vector instructions and the stalls made it half as fast. A word
// takes 10 packets: a rotation, the mask of the one before, the product of the third before that and its store. `spare` has
// room for 8 vectors, for the stores of the word before the first.
static __attribute__((noinline)) void puli_words(HVX_Vector *out, const HVX_Vector *codes, const HVX_Vector *sizes, HVX_Vector *spare) {
    const HVX_Vector keep = Q6_V_vsplat_R((int) 0x80018001);
    const HVX_Vector r1 = Q6_V_vsplat_R(4), r2 = Q6_V_vsplat_R(8), r3 = Q6_V_vsplat_R(12), r4 = Q6_V_vsplat_R(2);
    const HVX_Vector r5 = Q6_V_vsplat_R(6), r6 = Q6_V_vsplat_R(10), r7 = Q6_V_vsplat_R(14), r0 = Q6_V_vzero();
    uint32_t         step = 1024;  // to the next word: in the same tile, or in the next tile of this half
    __asm__ volatile(
        "   loop0(1f, #32)\n"
        "   .p2align 5\n"
        "1: { v16 = vmem(%[codes]++#1)\n                  v25 = vand(v25, %[keep])\n v26.h = vmpyi(v17.h, v23.h)\n vmem(%[p]+#5) = v26.new }\n"
        "   {                                                                      v26.h = vmpyi(v17.h, v24.h)\n vmem(%[p]+#6) = v26.new }\n"
        "   { v17 = vmem(%[sizes]++#1)\n v18.uw = vrotr(v16.uw, %[r0].uw)\n        v26.h = vmpyi(v17.h, v25.h)\n vmem(%[p]+#7) = v26.new }\n"
        "   { v19.uw = vrotr(v16.uw, %[r1].uw)\n v18 = vand(v18, %[keep])\n %[p] = %[out] }\n"
        "   { v20.uw = vrotr(v16.uw, %[r2].uw)\n v19 = vand(v19, %[keep])\n %[out] = add(%[out], %[step])\n %[step] = sub(%[both], %[step]) }\n"
        "   { v21.uw = vrotr(v16.uw, %[r3].uw)\n v20 = vand(v20, %[keep])\n v26.h = vmpyi(v17.h, v18.h)\n vmem(%[p]+#0) = v26.new }\n"
        "   { v22.uw = vrotr(v16.uw, %[r4].uw)\n v21 = vand(v21, %[keep])\n v26.h = vmpyi(v17.h, v19.h)\n vmem(%[p]+#1) = v26.new }\n"
        "   { v23.uw = vrotr(v16.uw, %[r5].uw)\n v22 = vand(v22, %[keep])\n v26.h = vmpyi(v17.h, v20.h)\n vmem(%[p]+#2) = v26.new }\n"
        "   { v24.uw = vrotr(v16.uw, %[r6].uw)\n v23 = vand(v23, %[keep])\n v26.h = vmpyi(v17.h, v21.h)\n vmem(%[p]+#3) = v26.new }\n"
        "   { v25.uw = vrotr(v16.uw, %[r7].uw)\n v24 = vand(v24, %[keep])\n v26.h = vmpyi(v17.h, v22.h)\n vmem(%[p]+#4) = v26.new }:endloop0\n"
        "   { v25 = vand(v25, %[keep])\n v26.h = vmpyi(v17.h, v23.h)\n vmem(%[p]+#5) = v26.new }\n"
        "   { v26.h = vmpyi(v17.h, v24.h)\n vmem(%[p]+#6) = v26.new }\n"
        "   { v26.h = vmpyi(v17.h, v25.h)\n vmem(%[p]+#7) = v26.new }\n"
        : [out] "+r"(out), [codes] "+r"(codes), [sizes] "+r"(sizes), [p] "+r"(spare), [step] "+r"(step)
        : [both] "r"(4096), [keep] "v"(keep), [r0] "v"(r0), [r1] "v"(r1), [r2] "v"(r2), [r3] "v"(r3), [r4] "v"(r4), [r5] "v"(r5), [r6] "v"(r6), [r7] "v"(r7)
        : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "lc0", "sa0", "memory");
}

// Sizes of the trits of 32 words. Lanes hold rows; each byte of `scale` is for 8 words, and bits 2i + 1 : 2i of gains[0] and
// gains[1] are for words i and 16 + i.
static __attribute__((noinline)) void puli_sizes(HVX_Vector *restrict out, const HVX_Vector *table, HVX_Vector scale, const HVX_Vector *gains) {
    const HVX_Vector low8 = Q6_V_vsplat_R(0x00ff00ff), h112 = Q6_Vh_vsplat_R(112), h171 = Q6_Vh_vsplat_R(171), h24 = Q6_Vh_vsplat_R(24);
    const HVX_Vector h10 = Q6_Vh_vsplat_R(10), zero = Q6_V_vzero();
    HVX_Vector       x[4], e[4], i[4], f[4], size[4][4];
    // vdelta controls that copy byte 0, 1, 2 or 3 of a word to all four.
    x[0] = Q6_V_vdelta_VV(scale, Q6_V_vsplat_R(0x03020100)), x[1] = Q6_V_vdelta_VV(scale, Q6_V_vsplat_R(0x02030001));
    x[2] = Q6_V_vdelta_VV(scale, Q6_V_vsplat_R(0x01000302)), x[3] = Q6_V_vdelta_VV(scale, Q6_V_vsplat_R(0x00010203));
    for (uint32_t b = 0; b < 4; b++) x[b] = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(x[b], low8), h112);
    for (uint32_t b = 0; b < 4; b++) e[b] = Q6_Vh_vmpyi_VhVh(x[b], h171);
    for (uint32_t b = 0; b < 4; b++) e[b] = Q6_Vuh_vlsr_VuhR(e[b], 12);  // x / 24
    for (uint32_t b = 0; b < 4; b++) i[b] = Q6_Vh_vmpyi_VhVh(e[b], h24);
    for (uint32_t b = 0; b < 4; b++) i[b] = Q6_Vh_vsub_VhVh(x[b], i[b]), f[b] = Q6_Vh_vsub_VhVh(e[b], h10);
    for (uint32_t b = 0; b < 4; b++) f[b] = Q6_Vh_vasl_VhR(f[b], 10);
    for (uint32_t g = 0; g < 4; g++) {
        const HVX_Vector t = table[g];
        HVX_VectorPair   p[4];
        for (uint32_t b = 0; b < 4; b++) p[b] = Q6_Wh_vlut16_VbVhR(i[b], t, 0);
        for (uint32_t b = 0; b < 4; b++) p[b] = Q6_Wh_vlut16or_WhVbVhR(p[b], i[b], t, 1);
        for (uint32_t b = 0; b < 4; b++) size[b][g] = Q6_Vh_vadd_VhVh(Q6_V_lo_W(p[b]), f[b]);
    }
    for (uint32_t b = 0; b < 4; b++) {
        const HVX_Vector s0 = size[b][0], s1 = size[b][1], s2 = size[b][2], s3 = size[b][3], g = gains[b / 2];
        for (uint32_t w = 0; w < 8; w += 2) {
            const int            shift = (int) (30 - (b % 2 * 8 + w) * 2);
            const HVX_Vector     t = Q6_Vw_vasl_VwR(g, shift), u = Q6_Vw_vasl_VwR(g, shift - 2);
            const HVX_VectorPred t1 = Q6_Q_vcmp_gt_VwVw(zero, t), t0 = Q6_Q_vcmp_gt_VwVw(zero, Q6_Vw_vadd_VwVw(t, t));
            const HVX_VectorPred u1 = Q6_Q_vcmp_gt_VwVw(zero, u), u0 = Q6_Q_vcmp_gt_VwVw(zero, Q6_Vw_vadd_VwVw(u, u));
            *out++ = Q6_V_vmux_QVV(t1, Q6_V_vmux_QVV(t0, s3, s2), Q6_V_vmux_QVV(t0, s1, s0));
            *out++ = Q6_V_vmux_QVV(u1, Q6_V_vmux_QVV(u0, s3, s2), Q6_V_vmux_QVV(u0, s1, s0));
        }
    }
}

static void unpack_puli(const Native *t, uint8_t *tiles, uint32_t half, const uint8_t *raw, HVX_Vector *temp, uint32_t row,
                        uint32_t col, uint32_t cols) {
    HVX_Vector      *words = temp, *mid = temp + 32, *gain = temp + 96, *scale = temp + 128, *sizes = temp + 160;
    const HVX_Vector low = Q6_V_vsplat_R(0x55555555), high = Q6_V_vsplat_R((int) 0xaaaaaaaa), r18 = Q6_V_vsplat_R(18);
    const uint32_t   g_row = t->k / 64, s_row = t->k / 128, rows = t->n - row < 32 ? t->n - row : 32;
    for (uint32_t c = 0; c < cols; c += 512) {
        // 32 words of gains are 8192 weights, and of scales 16384.
        if (c % 8192 == 0) {
            const uint32_t at = (col + c) / 64;
            transpose_cached(gain, t->gains + (size_t) row * g_row + at, g_row, g_row - at < VLEN ? g_row - at : VLEN, rows, mid);
        }
        if (c % 16384 == 0) {
            const uint32_t at = (col + c) / 128;
            transpose_cached(scale, t->scales + (size_t) row * s_row + at, s_row, s_row - at < VLEN ? s_row - at : VLEN, rows, mid);
        }
        transpose(words, raw + c / 4, t->raw_stride, mid);
        for (uint32_t w = 0; w < 32; w += 4) {  // sizes stay in place, signs move
            const HVX_Vector a = words[w], b = words[w + 1], d = words[w + 2], e = words[w + 3];
            const HVX_Vector ar = Q6_Vuw_vrotr_VuwVuw(a, r18), br = Q6_Vuw_vrotr_VuwVuw(b, r18);
            const HVX_Vector dr = Q6_Vuw_vrotr_VuwVuw(d, r18), er = Q6_Vuw_vrotr_VuwVuw(e, r18);
            words[w]     = Q6_V_vor_VV(Q6_V_vand_VV(a, low), Q6_V_vand_VV(ar, high));
            words[w + 1] = Q6_V_vor_VV(Q6_V_vand_VV(b, low), Q6_V_vand_VV(br, high));
            words[w + 2] = Q6_V_vor_VV(Q6_V_vand_VV(d, low), Q6_V_vand_VV(dr, high));
            words[w + 3] = Q6_V_vor_VV(Q6_V_vand_VV(e, low), Q6_V_vand_VV(er, high));
        }
        puli_sizes(sizes, t->s->gain_table, scale[c % 16384 / 512], gain + c % 8192 / 256);
        puli_words(tile_at(tiles, half, c), words, sizes, mid);
    }
}

// ---- Q8_0: 34 bytes per 32 weights, an fp16 scale and int8 codes. Weights become integers below 2^15 in a power of two
// that suits each row, then fp16. Returns those powers.

// Two blocks are 17 words of a row: { d0, codes 0-1 }, { 2-5 }, ... { 30-31, d1 }, then 8 whole words for the second.
// words is a ring of 64 vectors, `at` the place of the first. d: int16 scales of the two blocks.
static __attribute__((noinline)) void q8_blocks(HVX_Vector *restrict out, const HVX_Vector *restrict words, uint32_t at, HVX_Vector d0, HVX_Vector d1) {
    const HVX_Vector     zero = Q6_V_vzero(), high = Q6_V_vsplat_R((int) 0xff00ff00);
    const HVX_VectorPred upper = Q6_Q_vand_VR(Q6_V_vsplat_R(-1), (int) 0xffff0000);
    // code * 2^8 * d * 2^-15, for the even and the odd codes
#define FOUR(d, word)                                                                                                 \
    do {                                                                                                              \
        const HVX_Vector v = word;                                                                                    \
        *out++ = Q6_Vhf_equals_Vh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vb_vshuffe_VbVb(v, zero), d));                        \
        *out++ = Q6_Vhf_equals_Vh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_vand_VV(v, high), d));                              \
    } while (0)
    FOUR(d0, Q6_V_vmux_QVV(upper, words[at % 64], words[(at + 8) % 64]));  // codes 30, 31, 0, 1
    for (uint32_t i = 1; i < 8; i++) FOUR(d0, words[(at + i) % 64]);
    out += 16;
    for (uint32_t i = 9; i < 17; i++) FOUR(d1, words[(at + i) % 64]);
#undef FOUR
}

static HVX_Vector unpack_q8(const Native *t, uint8_t *tiles, uint32_t half, const uint8_t *raw, HVX_Vector *temp, uint32_t cols) {
    HVX_Vector *words = temp, *mid = temp + 64, *scales = temp + TEMP_FIXED;
    const HVX_Vector at = *(const HVX_Vector *) t->row_at;
    const HVX_VectorPair pair = Q6_W_vcombine_VV(Q6_Vw_vadd_VwVw(at, Q6_V_vsplat_R(34)), at);
    const uint32_t   pairs = cols / 64;
    const int        region = (int) (32 * t->raw_stride - 1);
    HVX_Vector       top = Q6_V_vzero();
    const HVX_Vector size = Q6_Vh_vsplat_R(0x7fff);
    for (uint32_t i = 0; i < pairs; i++) Q6_vgather_ARMWw(scales + i, (int) (raw + i * 68), region, pair);
    for (uint32_t i = 0; i < pairs; i++) top = Q6_Vh_vmax_VhVh(top, Q6_V_vand_VV(scales[i], size));
    top = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(top, Q6_V_vsplat_R(0xffff)), Q6_Vuw_vlsr_VuwR(top, 16));
    // Scales are below 2^(e - 14), and have 11 bits, so `up` makes them integers below 2^15.
    const HVX_Vector e  = Q6_Vuw_vlsr_VuwR(top, 10);
    const HVX_Vector up = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(127 + 14 + 15), e), 23);
    for (uint32_t i = 0, have = 0; i < pairs; i++) {
        if (i * 17 + 17 > have) transpose(words + have % 64, raw + have * 4, t->raw_stride, mid), have += 32;
        const HVX_Vector d0 = twice_near(mul_sf(sf_low_hf(scales[i]), up)), d1 = twice_near(mul_sf(sf_low_hf(Q6_Vuw_vlsr_VuwR(scales[i], 16)), up));
        q8_blocks(tile_at(tiles, half, i * 64), words, i * 17, d0, d1);
    }
    return Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(e, Q6_V_vsplat_R(127 - 14 - 15 + 7)), 23);
}

// ---- Q4_K: 144 bytes per 256 weights: fp16 scales of the scales and of the minimums, eight 6-bit scales and minimums, then
// 4-bit codes. Weight = d * scale * code - dmin * minimum. As for Q8_0, weights become integers, then fp16. Returns their units.

// Unpacks 64 weights: two tiles of this half, from the low and from the high codes of 8 words. sc: 16 * d * scale,
// unsigned. mn: dmin * minimum.
static __attribute__((noinline)) void q4k_blocks(HVX_Vector *restrict out, const HVX_Vector *restrict words, uint32_t at, HVX_Vector sc0,
                                                 HVX_Vector mn0, HVX_Vector sc1, HVX_Vector mn1) {
    const HVX_Vector zero = Q6_V_vzero(), top = Q6_Vh_vsplat_R(0xf000);
    for (uint32_t i = 0; i < 8; i++, out += 2) {
        // Each code in turn at the top of its halfword: code * 2^12 * sc * 2^-16 = code * d * scale,
        // rounded down, as mn is. Without mn the two errors would not cancel on average.
        const HVX_Vector v = words[at++ % 128];
#define WEIGHT(code, sc, mn) Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_Vuh_vmpy_VuhVuh_rs16(code, sc), mn))
        out[0]  = WEIGHT(Q6_Vh_vasl_VhR(v, 12), sc0, mn0), out[1] = WEIGHT(Q6_V_vand_VV(Q6_Vh_vasl_VhR(v, 4), top), sc0, mn0);
        out[32] = WEIGHT(Q6_V_vand_VV(Q6_Vb_vshuffe_VbVb(v, zero), top), sc1, mn1), out[33] = WEIGHT(Q6_V_vand_VV(v, top), sc1, mn1);
#undef WEIGHT
    }
}

static HVX_Vector unpack_q4k(const Native *t, uint8_t *tiles, uint32_t half, const uint8_t *raw, HVX_Vector *temp, uint32_t cols) {
    HVX_Vector *words = temp, *mid = temp + 128, *heads = temp + TEMP_FIXED;
    const HVX_Vector at = *(const HVX_Vector *) t->row_at;
    const uint32_t   steps = cols / 256;
    const int        region = (int) (32 * t->raw_stride - 1);
    const HVX_Vector size = Q6_V_vsplat_R(0x7fffffff), six = Q6_Vb_vsplat_R(0x3f), four = Q6_Vb_vsplat_R(0x0f), two = Q6_Vb_vsplat_R(0x30);
    const HVX_Vector byte = Q6_V_vsplat_R(0xff);
    HVX_Vector       top = Q6_V_vsplat_R(64 << 23);  // less than any scale
    for (uint32_t i = 0; i < steps; i++) {
        for (uint32_t j = 0; j < 4; j++) Q6_vgather_ARMVw(heads + i * 4 + j, (int) (raw + i * 144 + j * 4), region, at);
    }
    for (uint32_t i = 0; i < steps; i++) {
        const HVX_Vector d = Q6_V_vand_VV(sf_low_hf(heads[i * 4]), size);
        const HVX_Vector m = Q6_V_vand_VV(sf_low_hf(Q6_Vuw_vlsr_VuwR(heads[i * 4], 16)), size);
        top = Q6_Vw_vmax_VwVw(top, sf_qf(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d, splat_sf(63 * 15)), Q6_Vqf32_vmpy_VsfVsf(m, splat_sf(63)))));
    }
    const HVX_Vector e = Q6_Vuw_vlsr_VuwR(top, 23);                                       // weights are below 2^(e - 126)
    const HVX_Vector up = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(253 + 15), e), 23);  // and become integers below 2^15
    for (uint32_t i = 0, have = 0; i < steps; i++) {
        while (i * 36 + 36 > have) transpose(words + have % 128, raw + have * 4, t->raw_stride, mid), have += 32;
        const HVX_Vector *h = heads + i * 4;
        const HVX_Vector  d = mul_sf(sf_low_hf(h[0]), up), dm = mul_sf(sf_low_hf(Q6_Vuw_vlsr_VuwR(h[0], 16)), up);
        const HVX_Vector  d16 = mul_sf(d, splat_sf(16));  // below 2^16, as 15 * d * scale is below 2^15
        const HVX_Vector  s[2] = { Q6_V_vand_VV(h[1], six),
                                   Q6_V_vor_VV(Q6_V_vand_VV(h[3], four), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h[1], 2), two)) };
        const HVX_Vector  m[2] = { Q6_V_vand_VV(h[2], six),
                                   Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h[3], 4), four), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(h[2], 2), two)) };
        for (uint32_t p = 0; p < 4; p++) {  // sub-blocks 2p (low codes) and 2p + 1 (high codes)
            HVX_Vector sc[2], mn[2];
            for (uint32_t b = 0; b < 2; b++) {
                const int        shift = (int) ((2 * p + b) % 4 * 8);
                const HVX_Vector a = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(s[p / 2], shift), byte), c = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m[p / 2], shift), byte);
                sc[b] = twice_near(mul_sf(sf_w(a), d16)), mn[b] = twice_floor(mul_sf(sf_w(c), dm));
            }
            q4k_blocks(tile_at(tiles, half, i * 256 + p * 64), words, i * 36 + 4 + p * 8, sc[0], mn[0], sc[1], mn[1]);
        }
    }
    return Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(e, Q6_V_vsplat_R(253 + 15 - 254)), 23);
}

// ---- pieces: one chunk of K for one block of outputs. Worker w has blocks w, w + NATIVE_WORKERS, ...

typedef struct {
    uint32_t block, chunk, col, cols;
} Piece;

INLINE Piece piece_at(const Native *t, uint32_t w, uint32_t i) {
    Piece p = { .block = w + i / t->chunks * NATIVE_WORKERS, .chunk = i % t->chunks };
    p.col  = p.chunk * t->chunk;
    p.cols = t->padded - p.col < t->chunk ? t->padded - p.col : t->chunk;
    return p;
}

INLINE uint8_t *slot_at(const Native *t, uint32_t w, uint32_t i) {
    return t->areas + (size_t) w * t->area_bytes + (size_t) (i % SLOTS) * (t->tile_bytes + t->result_bytes);
}

// Stores the first n fp32 lanes of v.
INLINE void store_part(float *p, HVX_Vector v, uint32_t n) {
    if (n >= 32) storeu(p, v);
    else if (n) {
        const uintptr_t      a  = (uintptr_t) p, end = (a & 127) + n * 4;
        const HVX_VectorPred lo = Q6_Q_vsetq_R((int) (a & 127));
        v = Q6_V_vlalign_VVR(v, v, (int) (a & 127));
        if (end <= VLEN) {
            Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq2_R((int) end), lo), (HVX_Vector *) (a & ~127u), v);
        } else {
            Q6_vmem_QnRIV(lo, (HVX_Vector *) (a & ~127u), v);
            Q6_vmem_QRIV(Q6_Q_vsetq2_R((int) (end - VLEN)), (HVX_Vector *) (a & ~127u) + 1, v);
        }
    }
}

// Adds a tile of results, times `factor`, to the sums of 32 tokens, or starts them. Eight at a time, to hide latencies.
static __attribute__((noinline)) void add_tile(HVX_Vector *restrict sum, const HVX_Vector *restrict tile, HVX_Vector factor, int start) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    for (uint32_t r = 0; r < 16; r += 4, sum += 16) {
        HVX_VectorPair p[4];
        HVX_Vector     v[8];
        for (uint32_t i = 0; i < 4; i++) p[i] = Q6_Wqf32_vmpy_VhfVhf(tile[r + i], one);
        for (uint32_t i = 0; i < 8; i++) v[i] = sf_qf(i % 2 ? Q6_V_hi_W(p[i / 2]) : Q6_V_lo_W(p[i / 2]));
        for (uint32_t i = 0; i < 8; i++) v[i] = Q6_Vqf32_vmpy_VsfVsf(v[i], factor);
        if (!start) for (uint32_t i = 0; i < 8; i++) v[i] = Q6_Vqf32_vadd_Vqf32Vsf(v[i], sum[2 * i]);
        for (uint32_t i = 0; i < 8; i++) sum[2 * i] = sf_qf(v[i]);
    }
}

// Adds a piece's results to `sums`, which has 64 outputs per token. After the last chunk of K they go to y.
static void add_results(const Native *t, const Piece *p, const HVX_Vector *tiles, const HVX_Vector factor[2], HVX_Vector *sums) {
    for (uint32_t rb = 0; rb < t->row_blocks; rb++) {
        for (uint32_t h = 0; h < 2; h++, tiles += ACT_BYTES / VLEN) add_tile(sums + rb * 64 + h, tiles, factor[h], !p->chunk);
    }
    if (p->chunk + 1 < t->chunks) return;
    const uint32_t at = p->block * COLS, lanes = t->n - at < COLS ? t->n - at : COLS;
    for (uint32_t r = 0; r < t->m; r += 4) {
        const uint32_t have = t->m - r < 4 ? t->m - r : 4;
        HVX_Vector     v[8];
        for (uint32_t i = 0; i < 8; i++) v[i] = Q6_Vqf32_vmpy_VsfVsf(sums[r * 2 + i], splat_sf(t->token[r + i / 2]));
        for (uint32_t i = 0; i < 8; i++) v[i] = sf_qf(v[i]);
        for (uint32_t i = 0; i < have; i++) {
            float *y = t->y + (size_t) (r + i) * t->n + at;
            store_part(y, v[2 * i], lanes);
            if (lanes > 32) store_part(y + 32, v[2 * i + 1], lanes - 32);
        }
    }
}

static void native_worker(Native *t, uint32_t w) {
    Dma        q = { NULL };
    DmaDesc2   desc[RAWS];
    HVX_Vector factor[SLOTS][2];
    uint8_t   *raws = t->areas + (size_t) w * t->area_bytes + SLOTS * (t->tile_bytes + t->result_bytes);
    HVX_Vector *sums = (HVX_Vector *) (raws + RAWS * t->raw_bytes), *temp = sums + t->sum_bytes / VLEN;
    Progress  *g = &t->progress[w];
    const uint32_t count = w < t->blocks ? (t->blocks - w + NATIVE_WORKERS - 1) / NATIVE_WORKERS * t->chunks : 0;
    uint32_t   added = 0;
    uint64_t   unpack_ticks = 0, dma_ticks = 0;

    // Codes past K are read too. They meet zeros in x, but a scale must not be infinite.
    if (t->padded != t->k) for (uint32_t i = 0; i < RAWS * t->raw_bytes; i += VLEN) *(HVX_Vector *) (raws + i) = Q6_V_vzero();

#define RAW(i) (raws + (size_t) ((i) % RAWS) * t->raw_bytes)
#define FETCH(i)                                                                                                      \
    do {                                                                                                              \
        const Piece    p_ = piece_at(t, w, i);                                                                        \
        const uint32_t from_ = p_.col / t->unit * t->unit_bytes, to_ = from_ + p_.cols / t->unit * t->unit_bytes;     \
        const uint32_t rows_ = t->n - p_.block * COLS < COLS ? t->n - p_.block * COLS : COLS;                         \
        dma_push_2d(&q, &desc[(i) % RAWS], RAW(i), t->w + (size_t) p_.block * COLS * t->row_bytes + from_,            \
                    (to_ < t->row_bytes ? to_ : t->row_bytes) - from_, rows_, t->row_bytes, t->raw_stride);           \
    } while (0)
#define ADD_RESULTS()                                                                                                 \
    do {                                                                                                              \
        const Piece p_ = piece_at(t, w, added);                                                                       \
        add_results(t, &p_, (const HVX_Vector *) (slot_at(t, w, added) + t->tile_bytes), factor[added % SLOTS], sums);                             \
        added++;                                                                                                      \
    } while (0)

    for (uint32_t i = 0; i < RAWS && i < count; i++) FETCH(i);
    for (uint32_t r; (r = ADD(&t->next_rows, 2)) < t->m;) {
        pack_tokens(t, r);
        ADD(&t->rows_left, -1u);
    }
    for (uint32_t i = 0; i < count; i++) {
        const Piece p = piece_at(t, w, i);
        while (added + SLOTS <= i) {  // the slot still holds results
            if (!WAIT_JOB(t->s, LOAD(&g->done) > added)) goto out;
            ADD_RESULTS();
        }
        uint64_t t0 = HAP_perf_get_qtimer_count();
        dma_wait_2d(t->s, &desc[i % RAWS]);
        uint64_t t1 = HAP_perf_get_qtimer_count();
        dma_ticks += t1 - t0;
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t row = p.block * COLS + h * 32;
            const uint8_t *raw = RAW(i) + (size_t) h * 32 * t->raw_stride;
            uint8_t       *tiles = slot_at(t, w, i);
            HVX_Vector     f;
            if (row >= t->n) break;
            if (t->op == OP_HMX_TERN_PULI) {
                unpack_puli(t, tiles, h, raw, temp, row, p.col, p.cols);
                f = load_part(t->rows + (size_t) row * 4, t->n - row < 32 ? (t->n - row) * 4 : VLEN);
            } else {
                f = (t->op == OP_HMX_Q8_0 ? unpack_q8 : unpack_q4k)(t, tiles, h, raw, temp, p.cols);
            }
            factor[i % SLOTS][h] = mul_sf(f, splat_sf(t->out_scale));
        }
        unpack_ticks += HAP_perf_get_qtimer_count() - t1;
        STORE(&g->ready, i + 1);
        if (i + RAWS < count) FETCH(i + RAWS);
        while (LOAD(&g->done) > added) ADD_RESULTS();
    }
    while (added < count) {
        if (!WAIT_JOB(t->s, LOAD(&g->done) > added)) break;
        ADD_RESULTS();
    }
out:
    if (q.tail) (void) Q6_R_dmwait();
    ADD(&t->unpack_us, (unsigned int) HAP_perf_qtimer_count_to_us(unpack_ticks));
    ADD(&t->dma_us, (unsigned int) HAP_perf_qtimer_count_to_us(dma_ticks));
#undef ADD_RESULTS
#undef FETCH
#undef RAW
}

// The HMX thread takes pieces from whichever worker has one.
static void native_multiply(Native *t) {
    uint32_t taken[NATIVE_WORKERS] = { 0 }, w = 0;
    if (!WAIT_JOB(t->s, LOAD(&t->rows_left) == 0)) return;
    for (uint32_t left = t->blocks * t->chunks; left; left--) {
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        if (!WAIT_JOB(t->s, (w = (w + 1) % NATIVE_WORKERS, LOAD(&t->progress[w].ready) > taken[w]))) return;
        t->stall_ticks += HAP_perf_get_qtimer_count() - t0;
        const Piece    p        = piece_at(t, w, taken[w]);
        const uint32_t croutons = p.cols / 32, wei = (uint32_t) slot_at(t, w, taken[w]);
        uint8_t       *out      = (uint8_t *) wei + t->tile_bytes;
        const uint64_t c0       = HAP_perf_get_pcycles();
        for (uint32_t rb = 0; rb < t->row_blocks; rb++, out += 2 * ACT_BYTES) {
            const uint32_t act = (uint32_t) (t->act + ((size_t) rb * t->padded + p.col) * 64);
            const uint64_t t1 = HAP_perf_get_qtimer_count(), c1 = HAP_perf_get_pcycles();
            for (uint32_t i = 0; i < croutons; i += DEEP) {
                hmx_mul_f16(act + i * ACT_BYTES, wei + i * 4096, croutons - i < DEEP ? croutons - i : DEEP);
            }
            t->mul_pcycles += HAP_perf_get_pcycles() - c1;
            t->mul_ticks += HAP_perf_get_qtimer_count() - t1;
            hmx_store_f16(out, t->bias, 0);
        }
        (void) *(volatile uint8_t *) (out - 1);  // completes the HMX stores
        t->hmx_pcycles += HAP_perf_get_pcycles() - c0;
        STORE(&t->progress[w].done, ++taken[w]);
    }
}

static void native_job(void *arg, uint32_t tid) {
    if (tid) native_worker(arg, tid - 1);
    else native_multiply(arg);
}

// Splits VTCM for t->m tokens. 0 if they do not fit.
static uint32_t native_layout(Native *t) {
    t->row_blocks   = (t->m + 31) / 32;
    t->result_bytes = t->row_blocks * 2 * ACT_BYTES;
    t->sum_bytes    = t->row_blocks * 32 * COLS * 4;
    const uint64_t act = (uint64_t) t->row_blocks * t->padded * 64;
    for (uint32_t chunks = 1;; chunks++) {
        const uint32_t chunk = up((t->padded + chunks - 1) / chunks, CHUNK_STEP);
        t->chunk      = chunk < t->padded ? chunk : t->padded;
        t->chunks     = (t->padded + t->chunk - 1) / t->chunk;
        t->tile_bytes = t->chunk * 128;
        t->raw_stride = up(t->chunk / t->unit * t->unit_bytes, VLEN);
        t->raw_bytes  = COLS * t->raw_stride;
        t->temp_bytes = (TEMP_FIXED + t->chunk / t->unit * 4) * VLEN;
        t->area_bytes = up(SLOTS * (t->tile_bytes + t->result_bytes) + RAWS * t->raw_bytes + t->sum_bytes + t->temp_bytes, ACT_BYTES);
        const uint64_t all = 4096 + act + (uint64_t) NATIVE_WORKERS * t->area_bytes;
        if (all <= 4 * MIB) return 4 * MIB;
        if (all <= 8 * MIB) return 8 * MIB;
        if (t->chunk <= 1024) return 0;
    }
}

// All tokens, in as many passes over W as VTCM requires.
static int native_mul(Session *s, Native *t, Rsp *rsp) {
    const uint32_t m = t->m;
    uint32_t       vtcm, step = m;
    while (t->m = step, !(vtcm = native_layout(t))) {
        if (step <= 32) return AEE_ENOMEMORY;
        step = up((step + 1) / 2, 32);
    }
    Probe p;
    memset(&p, 0, sizeof(p));
    uint64_t t0 = HAP_perf_get_time_us();
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) return AEE_EFAILED;  // before VTCM, as every session does
    int rc = resources_take(s, vtcm, &p);
    rsp->lock_us    = HAP_perf_get_time_us() - t0;
    rsp->vtcm_bytes = vtcm;
    if (rc) {
        qurt_hvx_unlock();
        return rc;
    }
    t->bias  = s->vtcm;
    t->act   = s->vtcm + 4096;
    t->areas = t->act + (size_t) t->row_blocks * t->padded * 64;
    // Weights are below 59 (Puli) or 2^15, and |x| < 1. Scale the results so that none can overflow fp16.
    const float bound = (float) t->chunk * (t->op == OP_HMX_TERN_PULI ? 59.0f : 32768.0f);
    uint32_t    down = 1;
    while (bound > FP16_MAX * (float) down) down *= 2;
    t->out_scale = (float) down;
    bias_table(t->bias, half_inverse(down));
    for (uint32_t i = 0; i < 32; i++) t->row_at[i] = (int32_t) (i * t->raw_stride);
    qurt_hvx_unlock();  // this thread drives HMX; the fourth worker takes its HVX context

    t0 = HAP_perf_get_time_us();
    const float *x = t->x;
    float       *y = t->y;
    for (uint32_t r = 0; r < m && !s->stuck; r += step) {
        t->m          = m - r < step ? m - r : step;
        t->row_blocks = (t->m + 31) / 32;
        t->x = x + (size_t) r * t->k, t->y = y + (size_t) r * t->n;
        t->next_rows = 0, t->rows_left = (t->m + 1) / 2;
        memset(t->progress, 0, sizeof(t->progress));
        pool_run(s, native_job, t, NATIVE_WORKERS);
    }
    rsp->compute_us = HAP_perf_get_time_us() - t0;
    t0 = HAP_perf_get_time_us();
    resources_give(s, &p);
    rsp->release_us  = (uint32_t) (HAP_perf_get_time_us() - t0);
    rsp->mul_us      = HAP_perf_qtimer_count_to_us(t->mul_ticks);
    rsp->mul_pcycles = t->mul_pcycles, rsp->hmx_pcycles = t->hmx_pcycles;
    rsp->stall_us    = HAP_perf_qtimer_count_to_us(t->stall_ticks);
    rsp->unpack_us   = t->unpack_us / NATIVE_WORKERS, rsp->dma_wait_us = t->dma_us / NATIVE_WORKERS;
    rsp->n_slots     = t->chunks;
    rsp->dma_stops = s->dma_stops, rsp->dma_state = s->dma_state;
    s->dma_stops = 0;
    if (s->stuck) {
        rsp->stuck_line = s->stuck;
        return AEE_EEXPIRED;
    }
    return p.rc_hmx_unlock ? p.rc_hmx_unlock : p.rc_release;
}

// ---------------------------------------------------------------------------- exec

static uint8_t *resolve(const Session *s, Ref ref, uint64_t bytes, uint32_t align) {
    uint32_t i = ref.buf & 0x7fffffffu;
    if (!(ref.buf >> 31) || i >= MAX_MAPS || ref.off % align) return NULL;
    if (ref.off > s->map[i].size || bytes > s->map[i].size - ref.off) return NULL;
    return s->map[i].va + ref.off;
}

static int cache_sync(const void *p, uint64_t bytes) {
    return qurt_mem_cache_clean((qurt_addr_t) p, (qurt_size_t) bytes, QURT_MEM_CACHE_FLUSH_INVALIDATE,
                                QURT_MEM_DCACHE) == QURT_EOK ? AEE_SUCCESS : AEE_EFAILED;
}

static int overlaps(const uint8_t *a, uint64_t na, const uint8_t *b, uint64_t nb) { return a < b + nb && b < a + na; }

static int run_op(Session *s, const Req *q, Rsp *rsp) {
    const uint64_t m = q->m, k = q->k, n = q->n;
    const int      i8 = q->op == OP_HMX_I8 || q->op == OP_HVX_I8, dma = q->op == OP_DMA;
    const int      hmx = q->op == OP_HMX_I8 || q->op == OP_HMX_F16;
    if (q->op < OP_HMX_I8 || q->op > OP_DMA) return AEE_EUNSUPPORTED;
    if (q->flags & ~F_ALL || q->threads > THREADS || !q->reps || (q->reps > 1 && !hmx)) return AEE_EBADPARM;
    if (!m || m > MAX_ROWS || !k || k > MAX_K || k % 32 || !n || n > MAX_N || n % COLS) return AEE_EBADPARM;
    if (q->op == OP_HMX_F16 && (q->reps & (q->reps - 1) || q->reps > 1u << 14)) return AEE_EBADPARM;

    const uint64_t size = i8 || dma ? 1 : 2, na = m * k * size, nw = k * n * size + (i8 ? n * 4 : 0), no = m * n * 4;
    uint8_t *a = resolve(s, q->a, na, VLEN), *w = resolve(s, q->w, nw, VLEN), *o = resolve(s, q->out, no, VLEN);
    if (!w || (!dma && (!a || !o || overlaps(o, no, a, na) || overlaps(o, no, w, nw)))) return AEE_EBADPARM;

    int err = AEE_SUCCESS;
    if (!dma && !(q->flags & F_A_CLEAN)) err = cache_sync(a, na);
    if (!err && !(q->flags & F_W_CLEAN)) err = cache_sync(w, nw);
    if (err) return err;

    Gemm *g = memalign(VLEN, sizeof(*g));
    if (!g) return AEE_ENOMEMORY;
    memset(g, 0, sizeof(*g));
    g->s = s, g->a = a, g->w = w, g->out = o;
    g->m = q->m, g->k = q->k, g->n = q->n, g->reps = q->reps;
    g->i8          = i8;
    g->residual    = (q->flags & F_RESIDUAL) != 0;
    g->threads     = q->threads ? q->threads : THREADS;
    g->blocks      = q->n / COLS;
    g->block_bytes = (uint32_t) (k * COLS * size);
    g->wsum        = (const int32_t *) (w + k * n);
    err = gemm(s, g, q->op, rsp);
    free(g);
    rsp->macs = m * k * n * q->reps;
    return !err && !dma ? cache_sync(o, no) : err;
}

static int run_native(Session *s, const Req *q, Rsp *rsp) {
    const uint64_t m = q->m, k = q->k, n = q->n;
    const int      puli = q->op == OP_HMX_TERN_PULI, q8 = q->op == OP_HMX_Q8_0;
    if (q->flags & ~(F_A_CLEAN | F_W_CLEAN) || q->threads || q->reps != 1) return AEE_EBADPARM;
    if (!m || m > MAX_ROWS || !k || k > MAX_K || k % (puli ? 128 : q8 ? 32 : 256) || !n || n > MAX_N) return AEE_EBADPARM;

    // Puli: trits, gains, scales and row factors, each on a multiple of 256 bytes.
#define SECTION(x) (((x) + 255) & ~(uint64_t) 255)
    const uint64_t row = puli ? k / 4 : q8 ? k / 32 * 34 : k / 256 * 144;
    const uint64_t gains = SECTION(n * row), scales = gains + SECTION(n * k / 64), rows = scales + SECTION(n * k / 128);
    const uint64_t na = m * k * 4, nw = puli ? rows + n * 4 : n * row, no = m * n * 4;
#undef SECTION
    uint8_t *a = resolve(s, q->a, na, VLEN), *w = resolve(s, q->w, nw, puli ? 4 : 1), *o = resolve(s, q->out, no, VLEN);
    if (!a || !w || !o || overlaps(o, no, a, na) || overlaps(o, no, w, nw)) return AEE_EBADPARM;

    int err = q->flags & F_A_CLEAN ? AEE_SUCCESS : cache_sync(a, na);
    if (!err && !(q->flags & F_W_CLEAN)) err = cache_sync(w, nw);
    if (err) return err;

    Native *t = memalign(VLEN, sizeof(*t));
    if (!t) return AEE_ENOMEMORY;
    memset(t, 0, sizeof(*t));
    t->s = s, t->op = q->op, t->m = q->m, t->k = q->k, t->n = q->n;
    t->x = (const float *) a, t->y = (float *) o;
    t->w = w, t->gains = w + gains, t->scales = w + scales, t->rows = w + rows;
    t->unit       = puli ? 512 : q8 ? 128 : 256;
    t->unit_bytes = puli ? 128 : q8 ? 136 : 144;
    t->row_bytes  = (uint32_t) row;
    t->padded     = up(q->k, t->unit);
    t->blocks     = (q->n + COLS - 1) / COLS;
    err = native_mul(s, t, rsp);
    free(t);
    rsp->macs = m * k * n;
    return err ? err : cache_sync(o, no);
}

// The odd fp16 number nearest to x, which must be in the range of normal numbers. See puli_block().
static uint32_t odd_half(double x) {
    uint32_t e = 15;
    while (x >= 2) x /= 2, e++;
    while (x < 1) x *= 2, e--;
    return (e << 10) + (uint32_t) ((x - 1) * 512) * 2 + 1;
}

static void native_tables(Session *s) {
    static const double gain[4] = { 0.62, 0.86, 1.12, 1.48 };
    for (uint32_t g = 0; g < 4; g++) {
        double x = gain[g];
        for (uint32_t i = 0; i < 24; i++, x *= 1.0293022366434921) ((uint32_t *) &s->gain_table[g])[i] = odd_half(x);  // 2^(1/24)
    }
}

// ---------------------------------------------------------------------------- methods
//
// As in blood_htp_skel.c, only malformed envelopes fail the FastRPC call. The Windows stack was seen
// to deliver some DSP return codes as 0, so everything else is reported in the response.

static int do_close(remote_arg *pra) {
    Session *s = (Session *) (uintptr_t) pra[0].h64;
    if (!s) return AEE_EBADPARM;
    pool_stop(s);
    resources_drop(s);
    power_release(s);
    for (uint32_t i = 0; i < MAX_MAPS; i++) {
        if (s->map[i].size) HAP_munmap(s->map[i].va, (int) s->map[i].size);
    }
    qurt_mutex_destroy(&s->lock);
    free(s->words);
    free(s);
    return AEE_SUCCESS;
}

static int do_open(remote_arg *pra) {
    Session *s = memalign(VLEN, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    memset(s, 0, sizeof(*s));
    qurt_mutex_init(&s->lock);
    native_tables(s);
    power_vote(s, &s->power);
    pra[2].h64 = (uintptr_t) s;
    int rc = pool_start(s);
    if (rc) do_close(&pra[2]);
    return rc;
}

// Takes and returns every resource once and reports each step's return code.
static int do_probe(Session *s, remote_arg *pra) {
    if (pra[0].buf.nLen < sizeof(Probe)) return AEE_EBADPARM;
    qurt_mutex_lock(&s->lock);
    Probe              p    = s->power;
    unsigned int       vtcm = 0, cap = 0;
    p.magic  = BLOOD_HMX_MAGIC;
    p.arch   = __HEXAGON_ARCH__;
    p.n_hvx  = ((uint32_t) qurt_hvx_get_units() >> 8) & 0xff;
    HAP_compute_res_query_VTCM(0, &vtcm, NULL, NULL, NULL);
    p.vtcm_bytes = vtcm;
    p.rc_hmx_lock = p.rc_hmx_unlock = p.rc_release = -1;  // not reached
    resources_drop(s);
    if (!resources_take(s, 4 * MIB, &p)) {
        resources_give(s, &p);
        int rc = resources_drop(s);
        if (!p.rc_release) p.rc_release = rc;
    }
    if (HAP_power_get) {
        HAP_power_response_t r;
        memset(&r, 0, sizeof(r));
        r.type = HAP_power_get_clk_Freq;
        if (!HAP_power_get(NULL, &r)) p.core_hz = r.clkFreqHz;
    }
    p.preemption_rc     = (uint32_t) HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &cap);
    p.qurt_hmx_exported = &qurt_hmx_lock2 != NULL;
    qurt_mutex_unlock(&s->lock);
    memcpy(pra[0].buf.pv, &p, sizeof(p));
    return AEE_SUCCESS;
}

#include "parakeet_dsp.h"

static int do_exec(Session *s, remote_arg *pra) {
    Req q;
    Rsp r;
    if (pra[0].buf.nLen < sizeof(q) || pra[1].buf.nLen < sizeof(r)) return AEE_EBADPARM;
    memcpy(&q, pra[0].buf.pv, sizeof(q));
    memset(&r, 0, sizeof(r));
    qurt_mutex_lock(&s->lock);
    uint64_t t0 = HAP_perf_get_time_us(), c0 = HAP_perf_get_pcycles();
    if (q.op >= OP_HMX_TERN_PULI && q.op <= OP_HMX_Q4_K) {
        r.status = run_native(s, &q, &r);
    } else if (q.op != OP_PING) {
        int locked = qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK;
        r.status   = locked ? run_op(s, &q, &r) : AEE_EFAILED;
        if (locked) qurt_hvx_unlock();
    }
    r.us      = HAP_perf_get_time_us() - t0;
    r.pcycles = HAP_perf_get_pcycles() - c0;
    qurt_mutex_unlock(&s->lock);
    memcpy(pra[1].buf.pv, &r, sizeof(r));
    return AEE_SUCCESS;
}

// In { i32 fd, u32 size }, out { u32 buf_id, i32 status }.
static int do_map(Session *s, remote_arg *pra) {
    int32_t q[2], r[2] = { 0, AEE_ENOMEMORY };
    if (pra[0].buf.nLen < sizeof(q) || pra[1].buf.nLen < sizeof(r)) return AEE_EBADPARM;
    memcpy(q, pra[0].buf.pv, sizeof(q));
    if (q[0] < 0 || q[1] <= 0) return AEE_EBADPARM;
    qurt_mutex_lock(&s->lock);
    for (uint32_t i = 0; i < MAX_MAPS; i++) {
        if (s->map[i].size) continue;
        void *va = HAP_mmap(NULL, q[1], HAP_PROT_READ | HAP_PROT_WRITE, 0, q[0], 0);
        r[1]     = va == (void *) -1 || !va ? AEE_EMMAP : AEE_SUCCESS;
        if (!r[1]) s->map[i].va = va, s->map[i].size = (uint32_t) q[1], r[0] = (int32_t) (0x80000000u | i);
        break;
    }
    qurt_mutex_unlock(&s->lock);
    memcpy(pra[1].buf.pv, r, sizeof(r));
    return AEE_SUCCESS;
}

// In { u32 buf_id, u32 0 }, out { i32 status, u32 0 }.
static int do_unmap(Session *s, remote_arg *pra) {
    uint32_t q[2];
    int32_t  r[2] = { AEE_ENOSUCHMAP, 0 };
    if (pra[0].buf.nLen < sizeof(q) || pra[1].buf.nLen < sizeof(r)) return AEE_EBADPARM;
    memcpy(q, pra[0].buf.pv, sizeof(q));
    const uint32_t i = q[0] & 0x7fffffffu;
    if (!(q[0] >> 31) || i >= MAX_MAPS) return AEE_EBADPARM;
    qurt_mutex_lock(&s->lock);
    if (s->map[i].size) {
        r[0] = HAP_munmap(s->map[i].va, (int) s->map[i].size);
        if (!r[0]) s->map[i].size = 0;
    }
    qurt_mutex_unlock(&s->lock);
    memcpy(pra[1].buf.pv, r, sizeof(r));
    return AEE_SUCCESS;
}

__attribute__((visibility("default")))
int blood_hmx_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    Session       *s     = (Session *) (uintptr_t) h;
    const uint32_t shape = sc & 0x00ffffffu;
#define SHAPE(in, out, hin, hout) REMOTE_SCALARS_MAKEX(0, 0, in, out, hin, hout)
    switch (REMOTE_SCALARS_METHOD(sc)) {
        case M_OPEN:      return shape == SHAPE(2, 0, 0, 1) ? do_open(pra) : AEE_EBADPARM;
        case M_CLOSE:     return shape == SHAPE(0, 0, 1, 0) ? do_close(pra) : AEE_EBADPARM;
        case M_PROBE:     return s && shape == SHAPE(0, 1, 0, 0) ? do_probe(s, pra) : AEE_EBADPARM;
        case M_EXEC:      return s && shape == SHAPE(1, 1, 0, 0) ? do_exec(s, pra) : AEE_EBADPARM;
        case M_MAP_BUF:   return s && shape == SHAPE(1, 1, 0, 0) ? do_map(s, pra) : AEE_EBADPARM;
        case M_UNMAP_BUF: return s && shape == SHAPE(1, 1, 0, 0) ? do_unmap(s, pra) : AEE_EBADPARM;
        case M_PARAKEET:  return s && shape == SHAPE(1, 1, 0, 0) ? do_parakeet(s, pra) : AEE_EBADPARM;
    }
    return AEE_EUNSUPPORTED;
}
