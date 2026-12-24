# Live test and benchmark of build\libblood_htp_v73.so on the NPU. Native Windows ARM64 PowerShell only.
# Checks every op against a CPU reference on random data, then measures speed. Exits 0 if all pass.
param(
    [string]$Build = "$PSScriptRoot\build",
    [int]$Runs     = 50,
    [switch]$BenchOnly,
    [switch]$SessionsOnly
)
$ErrorActionPreference = "Stop"
if ($env:PROCESSOR_ARCHITECTURE -ne "ARM64") { throw "needs a native ARM64 PowerShell" }

# libcdsprpc.dll sees only the environment its process started with, so run in a child that has it.
$Build = (Resolve-Path -LiteralPath $Build).Path
if ($env:BLOOD_SKEL_TEST_CHILD -ne $Build) {
    $env:ADSP_LIBRARY_PATH = $env:BLOOD_SKEL_TEST_CHILD = $Build
    $flags = @("-Build", $Build, "-Runs", $Runs)
    if ($BenchOnly) { $flags += "-BenchOnly" }
    if ($SessionsOnly) { $flags += "-SessionsOnly" }
    try { & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath @flags }
    finally { Remove-Item Env:\BLOOD_SKEL_TEST_CHILD }
    exit $LASTEXITCODE
}
$image = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Services\qcnspmcdm").ImagePath
$dll   = Join-Path (Split-Path ($image -replace '^\\SystemRoot', $env:SystemRoot)) "libcdsprpc.dll"

$source = @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

public unsafe static class Skel {
    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)] static extern IntPtr LoadLibraryExW(string p, IntPtr h, uint f);
    const string L = "libcdsprpc.dll", Uri = "file:///libblood_htp_v73.so?blood_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    [DllImport(L)] static extern int remote_session_control(uint req, void* data, uint len);
    [DllImport(L, CharSet = CharSet.Ansi)] static extern int remote_handle64_open(string uri, out ulong h);
    [DllImport(L)] static extern int remote_handle64_invoke(ulong h, uint sc, Arg* pra);
    [DllImport(L)] static extern int remote_handle64_close(ulong h);
    [DllImport(L)] static extern byte* rpcmem_alloc(int heap, uint flags, int size);
    [DllImport(L)] static extern int rpcmem_to_fd(void* p);
    [DllImport(L)] static extern void rpcmem_free(void* p);
    [DllImport(L)] static extern int fastrpc_mmap(int domain, int fd, void* addr, int off, UIntPtr len, int flags);
    [DllImport(L)] static extern int fastrpc_munmap(int domain, int fd, void* addr, UIntPtr len);

    struct Arg { public void* pv; public ulong len; }
    public struct Req {
        public uint op, flags, m, n, k; public float eps; public uint val, r0;
        public uint aBuf, aOff, bBuf, bOff, oBuf, oOff, r1, r2;
    }
    public struct Rsp { public int status; public uint val; public ulong time, us, cycles; }
    public struct Batch { public int status; public uint done; public ulong us, cycles; }

    const uint PING = 0, ADD = 1, MATMUL = 2, Q8 = 3, RMS = 4, Q4 = 5, TERN = 6;
    const int EBADPARM = unchecked((int)0x8000040E), EUNSUPPORTED = unchecked((int)0x80000414);
    const int SIZE = 96 << 20;
    static ulong h; static byte* mem; static uint id; static int fd, failures;
    static Random rng = new Random(1);

    static void Say(string f, params object[] a) { Console.WriteLine(f, a); }
    static void Check(bool ok, string f, params object[] a) {
        if (!ok) failures++;
        Say((ok ? "  ok    " : "  FAIL  ") + f, a);
    }
    static void Must(int rc, string what) { if (rc != 0) throw new Exception(what + " failed: 0x" + rc.ToString("X8")); }

    static Rsp Exec(Req q) {
        Rsp r = new Rsp(); Arg* a = stackalloc Arg[2];
        a[0].pv = &q; a[0].len = 64; a[1].pv = &r; a[1].len = 32;
        Must(remote_handle64_invoke(h, 0x03010100, a), "exec_op");
        return r;
    }
    static int ExecBatch(Req[] q, int bytes, out Batch b) {
        Batch r = new Batch(); Arg* a = stackalloc Arg[2]; int rc;
        fixed (Req* p = q) {
            a[0].pv = p; a[0].len = (ulong)bytes; a[1].pv = &r; a[1].len = 24;
            rc = remote_handle64_invoke(h, 0x06010100, a);
        }
        b = r; return rc;
    }
    static Req Op(uint op, uint m, uint n, uint k, int a, int b, int o) {
        Req q = new Req(); q.op = op; q.m = m; q.n = n; q.k = k;
        q.aBuf = q.bBuf = q.oBuf = id; q.aOff = (uint)a; q.bOff = (uint)b; q.oOff = (uint)o;
        return q;
    }

    static float Half(ushort v) {
        int e = (v >> 10) & 31; float f = v & 1023;
        f = e == 0 ? f * (float)Math.Pow(2, -24) : (1024 + f) * (float)Math.Pow(2, e - 25);
        return (v & 0x8000) != 0 ? -f : f;
    }
    static void Floats(int off, int n, double scale) {
        float* p = (float*)(mem + off);
        for (int i = 0; i < n; i++) p[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
    }
    // Scales vary by 2^6 and in sign from block to block, so a scale applied to a wrong lane shows up.
    static void Weights(int off, int blocks, int block) {
        byte* w = mem + off;
        byte[] r = new byte[blocks * block]; rng.NextBytes(r); Marshal.Copy(r, 0, (IntPtr)w, r.Length);
        for (int b = 0; b < blocks; b++) {
            int v = (rng.Next(2) << 15) | (rng.Next(8, 14) << 10) | rng.Next(1024);
            w[b * block] = (byte)v; w[b * block + 1] = (byte)(v >> 8);
        }
    }

    // Returns the largest error relative to sum(|w[i] * x[i]|), which is what bounds rounding error.
    static double GemvError(uint op, int m, int n, int wOff, int xOff, int yOff) {
        int block = op == Q4 ? 18 : 34, blocks = n / 32; double worst = 0;
        sbyte[] xq = new sbyte[n]; float[] dx = new float[blocks];
        float* x = (float*)(mem + xOff), y = (float*)(mem + yOff);
        for (int b = 0; b < blocks; b++) {
            float mx = 0;
            for (int i = 0; i < 32; i++) mx = Math.Max(mx, Math.Abs(x[b * 32 + i]));
            dx[b] = mx / 127f;
            for (int i = 0; i < 32; i++) xq[b * 32 + i] = dx[b] == 0 ? (sbyte)0 : (sbyte)Math.Round(x[b * 32 + i] * (1f / dx[b]), MidpointRounding.AwayFromZero);
        }
        for (int r = 0; r < m; r++) {
            double sum = 0, mag = 0; byte* w = mem + wOff + (long)r * blocks * block;
            for (int b = 0; b < blocks; b++, w += block) {
                int dot = 0, abs = 0;
                for (int i = 0; i < 32; i++) {
                    int q = op == Q8 ? (sbyte)w[2 + i] : (i < 16 ? w[2 + i] & 15 : w[2 + i - 16] >> 4) - 8;
                    dot += q * xq[b * 32 + i]; abs += Math.Abs(q * xq[b * 32 + i]);
                }
                double d = (double)Half((ushort)(w[0] | w[1] << 8)) * dx[b];
                sum += dot * d; mag += abs * Math.Abs(d);
            }
            worst = Math.Max(worst, Math.Abs(y[r] - sum) / (mag + 1e-30));
        }
        return worst;
    }

    static void Fill(int off, int bytes) { for (int i = 0; i < bytes; i++) mem[off + i] = 0xA5; }
    static bool Intact(int off, int bytes) { for (int i = 0; i < bytes; i++) if (mem[off + i] != 0xA5) return false; return true; }

    // Ties within float precision may round either way on the DSP. Drop them: one int8 step is a large error.
    static void DropTies(float* x, int n) {
        for (int b = 0; b < n; b += 32) {
            float mx = 0;
            for (int i = b; i < b + 32; i++) mx = Math.Max(mx, Math.Abs(x[i]));
            for (int i = b; i < b + 32; i++) if (Math.Abs(Math.Abs(x[i]) * 127.0 / mx % 1 - 0.5) < 1e-4) x[i] = 0;
        }
    }

    static void TestGemv(uint op, int m, int n, int wPad, int yPad) {
        int block = op == Q4 ? 18 : 34, w = 4096 + wPad, x = 60 << 20, y = (62 << 20) + yPad;
        Weights(w, m * n / 32, block); Floats(x, n, 3); DropTies((float*)(mem + x), n);
        for (int i = 0; i < 32 && n > 64; i++) ((float*)(mem + x))[32 + i] = 0;  // an all-zero block
        Fill(y - 64, m * 4 + 128);
        Rsp r = Exec(Op(op, (uint)m, (uint)n, 0, w, x, y));
        double e = r.status == 0 ? GemvError(op, m, n, w, x, y) : 1;
        Check(r.status == 0 && e < 1e-6 && Intact(y - 64, 64) && Intact(y + m * 4, 64),
            "{0} m={1} n={2} w%128={3} y%128={4}: rel_err={5:E1} status={6:X}", op == Q4 ? "gemv_q4_0" : "gemv_q8_0", m, n, w % 128, y % 128, e, r.status);
    }
    // OP_TERN_PULI_GEMV: 2-bit trits, 2-bit gains per 16, log scales per 128 and row factors, each array 256-aligned.
    static readonly double[] Gains = { 0.62, 0.86, 1.12, 1.48 };
    static int Up(long x) { return (int)((x + 255) & ~255L); }
    static int TernG(int m, int k) { return Up((long)m * k / 4); }
    static int TernS(int m, int k) { return TernG(m, k) + Up((long)m * k / 64); }
    static int TernR(int m, int k) { return TernS(m, k) + Up((long)m * k / 128); }
    static int TernBytes(int m, int k) { return TernR(m, k) + m * 4; }
    static void TernWeights(int off, int m, int k) {
        byte* w = mem + off; int g = TernG(m, k), s = TernS(m, k), r = TernR(m, k);
        byte[] b = new byte[r]; rng.NextBytes(b);
        // Code 2 does not exist: turn it into 0.
        for (int i = 0; i < m * (k / 4); i++) { int two = (b[i] >> 1) & ~b[i] & 0x55; b[i] = (byte)(b[i] & ~(two << 1)); }
        Marshal.Copy(b, 0, (IntPtr)w, r);
        for (int i = 0; i < m; i++) ((float*)(w + r))[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
    }
    // x as the DSP quantizes it (see ABI.md), as doubles. With drop, zeroes what float rounding could tip either way.
    static double[] TernQuantize(float* x, int k, bool drop) {
        double[] o = new double[k]; float top = 0;
        for (int i = 0; i < k; i++) top = Math.Max(top, Math.Abs(x[i]));
        if (top == 0) return o;
        for (int g = 0; g < k; g += 16) {
            float mx = 0; for (int i = 0; i < 16; i++) mx = Math.Max(mx, Math.Abs(x[g + i]));
            double ratio = (double)mx / top * 256 * (1 - Math.Pow(2, -16));
            if (drop && ratio > 1e-3 && Math.Abs(ratio - Math.Round(ratio)) < 1e-3 && mx != top) { for (int i = 0; i < 16; i++) x[g + i] = 0; continue; }
            double unit = top * Math.Min(256, Math.Floor(ratio) + 1) / (127.0 * 256);
            for (int i = 0; i < 16; i++) {
                double q = x[g + i] / unit;
                if (drop && Math.Abs(Math.Abs(q) % 1 - 0.5) < 1e-4) { x[g + i] = 0; q = 0; }
                o[g + i] = Math.Round(q, MidpointRounding.AwayFromZero) * unit;
            }
        }
        return o;
    }
    // Largest errors relative to sum(|w * x|): against exact arithmetic on the quantized x, and on x itself.
    static double TernError(int m, int k, int wOff, int xOff, int yOff, out double unquantized) {
        byte* w = mem + wOff; int G = TernG(m, k), S = TernS(m, k), R = TernR(m, k); double worst = 0; unquantized = 0;
        float* x = (float*)(mem + xOff), y = (float*)(mem + yOff); double[] xq = TernQuantize(x, k, false);
        for (int r = 0; r < m; r++) {
            double sum = 0, exact = 0, mag = 0;
            for (int i = 0; i < k; i += 16) {
                uint bits = ((uint*)w)[r * (k / 16) + i / 16]; double d = 0, e = 0, a = 0;
                for (int j = 0; j < 16; j++, bits >>= 2) {
                    int t = (int)(bits & 3); if (t == 0) continue;
                    if (t == 3) { d -= xq[i + j]; e -= x[i + j]; } else { d += xq[i + j]; e += x[i + j]; }
                    a += Math.Abs(xq[i + j]);
                }
                double f = Gains[(w[G + r * (k / 64) + i / 64] >> (i / 16 % 4 * 2)) & 3] * Math.Pow(2, (w[S + r * (k / 128) + i / 128] - 128) / 24.0);
                sum += d * f; exact += e * f; mag += a * f;
            }
            double row = ((float*)(w + R))[r]; mag = mag * Math.Abs(row) + 1e-30;
            worst = Math.Max(worst, Math.Abs(y[r] - sum * row) / mag); unquantized = Math.Max(unquantized, Math.Abs(y[r] - exact * row) / mag);
        }
        return worst;
    }
    static void TestTern(int m, int k, int pad, bool extreme) {
        int w = 4096 + pad, x = (60 << 20) + pad, y = (80 << 20) + pad; float* px = (float*)(mem + x);
        TernWeights(w, m, k); Floats(x, k, 3);
        if (extreme) {  // every product at its largest and of one sign
            for (int i = 0; i < k; i++) px[i] = i % 3 == 0 ? -7 : 7;
            for (int i = 0; i < m * k; i++) { int at = w + i / 4, sh = i % 4 * 2; mem[at] = (byte)(mem[at] & ~(3 << sh) | (i % k % 3 == 0 ? 3 : 1) << sh); }
            for (int i = TernG(m, k); i < TernR(m, k); i++) mem[w + i] = 255;
        } else {
            for (int g = 0; g < k / 16; g++) { float f = (float)Math.Pow(2, -rng.Next(6)); for (int i = 0; i < 16; i++) px[g * 16 + i] *= f; }
            for (int i = 0; i < 128 && k > 256; i++) px[128 + i] = 0;  // an all-zero block
            for (int i = 0; i < 3; i++) TernQuantize(px, k, true);  // a drop can lower a group's maximum
        }
        Fill(y - 64, m * 4 + 128);
        Rsp r = Exec(Op(TERN, (uint)m, (uint)k, 0, w, x, y));
        double u = 0, e = r.status == 0 ? TernError(m, k, w, x, y, out u) : 1;
        Check(r.status == 0 && e < 1e-6 && u < 2e-2 && Intact(y - 64, 64) && Intact(y + m * 4, 64),
            "tern_puli_gemv m={0} k={1} pad={2}{3}: rel_err={4:E1} (unquantized x: {5:E1}) status={6:X}", m, k, pad, extreme ? " extreme" : "", e, u, r.status);
    }

    static void TestMatmul(int m, int n, int k) {
        int a = 4096, b = 20 << 20, o = 60 << 20;
        Floats(a, m * k, 1); Floats(b, n * k, 1); Fill(o - 64, m * n * 4 + 128);
        Rsp r = Exec(Op(MATMUL, (uint)m, (uint)n, (uint)k, a, b, o));
        double worst = r.status == 0 ? 0 : 1; float* A = (float*)(mem + a), B = (float*)(mem + b), O = (float*)(mem + o);
        for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) {
            double s = 0, g = 1e-30;
            for (int t = 0; t < k; t++) { double v = (double)A[i * k + t] * B[j * k + t]; s += v; g += Math.Abs(v); }
            worst = Math.Max(worst, Math.Abs(O[i * n + j] - s) / g);
        }
        Check(worst < 1e-6 && Intact(o - 64, 64) && Intact(o + m * n * 4, 64), "matmul_f32 {0}x{1}x{2}: rel_err={3:E1}", m, n, k, worst);
    }

    static void Correctness() {
        Say("== quantized GEMV");
        int[] ms = { 1, 3, 4, 5, 16, 17, 33, 131 };
        int[] ns = { 32, 64, 96, 128, 160, 544, 1024, 2080, 4096 };
        foreach (uint op in new uint[] { Q8, Q4 }) {
            foreach (int m in ms) foreach (int n in ns) TestGemv(op, m, n, 0, 0);
            TestGemv(op, 67, 2048, 2, 4); TestGemv(op, 67, 4096, 77, 60); TestGemv(op, 64, 1056, 127, 124);
            TestGemv(op, 2048, 4096, 0, 0); TestGemv(op, 9, 65536, 0, 0); TestGemv(op, 3, 262144, 6, 0);
        }
        Say("== ternary GEMV");
        foreach (int m in new int[] { 1, 3, 4, 5, 31, 32, 33, 131 }) foreach (int k in new int[] { 128, 256, 384, 512, 640, 1024, 1152, 1536, 4096, 6656, 16896 }) TestTern(m, k, 0, false);
        foreach (int k in new int[] { 128, 1920, 4096, 6656 }) { TestTern(67, k, 4, false); TestTern(35, k, 60, false); TestTern(37, k, 0, true); }
        TestTern(600, 6656, 0, false); TestTern(150, 19968, 0, false); TestTern(9, 65536, 128, false); TestTern(3, 1048576, 0, false);
        Say("== f32 ops");
        foreach (int m in new int[] { 1, 2, 7, 16, 65 }) foreach (int n in new int[] { 1, 3, 4, 63, 130 }) foreach (int k in new int[] { 1, 31, 32, 257, 5000 }) TestMatmul(m, n, k);

        int A = 4096, B = 1 << 20, O = 2 << 20;
        foreach (int n in new int[] { 1, 31, 1000 }) {
            Floats(A, n, 5); Floats(B, n, 5); double e = 0;
            Rsp r = Exec(Op(ADD, 0, (uint)n, 0, A, B, O));
            for (int i = 0; i < n; i++) e = Math.Max(e, Math.Abs(((float*)(mem + O))[i] - ((float*)(mem + A))[i] - ((float*)(mem + B))[i]));
            Check(r.status == 0 && e < 1e-5, "vec_add_f32 n={0}: err={1:E1}", n, e);
            Req q = Op(RMS, 3, (uint)n, 0, A, B, O); q.eps = 1e-6f; Floats(A, 3 * n, 5); e = 0;
            r = Exec(q);
            for (int j = 0; j < 3; j++) {
                float* x = (float*)(mem + A) + j * n; double s = 0;
                for (int i = 0; i < n; i++) s += (double)x[i] * x[i];
                s = 1 / Math.Sqrt(s / n + 1e-6);
                for (int i = 0; i < n; i++) e = Math.Max(e, Math.Abs(((float*)(mem + O))[j * n + i] - x[i] * s * ((float*)(mem + B))[i]));
            }
            Check(r.status == 0 && e < 1e-4, "rmsnorm_f32 3x{0}: err={1:E1}", n, e);
        }

        Say("== exec_batch");
        // A chain: y1 = W8 x, y2 = y1 + b, y3 = rmsnorm(y2), y4 = W4 y3. Compared with single calls.
        int N = 1024, w8 = 4 << 20, w4 = 8 << 20, x0 = 1 << 20, b0 = x0 + 8192, t = x0 + 65536;
        Weights(w8, N * N / 32, 34); Weights(w4, N * N / 32, 18); Floats(x0, N, 1); Floats(b0, N, 1);
        Req[] chain = {
            Op(Q8, (uint)N, (uint)N, 0, w8, x0, t), Op(ADD, 0, (uint)N, 0, t, b0, t + 8192),
            Op(RMS, 1, (uint)N, 0, t + 8192, b0, t + 16384), Op(PING, 0, 0, 0, 0, 0, 0), Op(Q4, (uint)N, (uint)N, 0, w4, t + 16384, t + 24576) };
        foreach (Req q in chain) Must(Exec(q).status, "chain op");
        byte[] want = new byte[32768], got = new byte[32768];
        Marshal.Copy((IntPtr)(mem + t), want, 0, want.Length); Fill(t, want.Length);
        Batch bt; int rc = ExecBatch(chain, chain.Length * 64, out bt);
        Marshal.Copy((IntPtr)(mem + t), got, 0, got.Length);
        bool same = true; for (int j = 0; j < 4; j++) for (int i = 0; i < N * 4; i++) same &= want[j * 8192 + i] == got[j * 8192 + i];
        Check(rc == 0 && bt.status == 0 && bt.done == 5 && same, "chain of 5 equals single calls bit for bit: status={0:X} done={1} dsp={2} us cycles={3}", bt.status, bt.done, bt.us, bt.cycles);

        Req bad = chain[1]; bad.n = 0;
        rc = ExecBatch(new Req[] { chain[0], bad, chain[2] }, 192, out bt);
        Check(rc == 0 && bt.status == EBADPARM && bt.done == 1, "stops at a bad op: status={0:X} done={1}", bt.status, bt.done);
        Req inl = chain[1]; inl.aBuf = 0;
        rc = ExecBatch(new Req[] { inl }, 64, out bt);
        Check(rc == 0 && bt.status == EBADPARM && bt.done == 0, "rejects an inline operand: status={0:X}", bt.status);
        rc = ExecBatch(chain, 100, out bt);
        Check(rc != 0, "rejects a length that is not n * 64: rc={0:X}", rc);

        Say("== errors and inline operands");
        Check(Exec(Op(TERN, 4, 192, 0, w8, x0, t)).status == EBADPARM, "ternary k not a multiple of 128");
        Check(Exec(Op(TERN, 4, 128, 0, SIZE - TernBytes(4, 128) + 4, x0, t)).status == EBADPARM, "ternary weights out of range");
        Check(Exec(Op(TERN, 4, 128, 0, w8 + 2, x0, t)).status == EBADPARM, "ternary weights not 4-aligned");
        Check(Exec(Op(TERN, 1u << 28, 1u << 28, 0, w8, x0, t)).status == EBADPARM, "ternary dimensions that overflow 32 bits");
        TernWeights(SIZE - TernBytes(4, 128), 4, 128);
        Check(Exec(Op(TERN, 4, 128, 0, SIZE - TernBytes(4, 128), x0, t)).status == 0, "ternary weights ending at the buffer's end");
        Check(Exec(Op(99, 1, 1, 1, 0, 0, 0)).status == EUNSUPPORTED, "unknown op");
        Check(Exec(Op(Q4, 4, 33, 0, w4, x0, t)).status == EBADPARM, "n not a multiple of 32");
        Check(Exec(Op(Q4, 4, 32, 0, SIZE - 71, x0, t)).status == EBADPARM, "weights out of range by one byte");
        Check(Exec(Op(Q4, 4, 32, 0, SIZE - 72, x0, t)).status == 0, "weights ending at the buffer's end");
        Check(Exec(Op(Q8, 4, 32, 0, w8, x0, x0 + 64)).status == EBADPARM, "output overlapping x");
        {
            Req q = Op(Q8, 64, (uint)N, 0, w8, 0, 0); q.bBuf = 0; q.oBuf = 0; Rsp r = new Rsp(); Arg* a = stackalloc Arg[4];
            byte[] yi = new byte[256], xi = new byte[N * 4]; Marshal.Copy((IntPtr)(mem + x0), xi, 0, xi.Length);
            fixed (byte* py = yi, px = xi) {
                a[0].pv = &q; a[0].len = 64; a[1].pv = px; a[1].len = (ulong)N * 4; a[2].pv = &r; a[2].len = 32; a[3].pv = py; a[3].len = 256;
                Must(remote_handle64_invoke(h, 0x03020200, a), "inline exec");
            }
            same = r.status == 0; for (int i = 0; i < 256; i++) same &= yi[i] == want[i];
            Check(same, "inline x and y equal mapped ones");
        }
        {   // Inline weights take the L2 path instead of DMA.
            Req q = Op(Q8, 64, (uint)N, 0, 0, 0, 0); q.aBuf = 0; q.bBuf = 1; q.oBuf = 0; Rsp r = new Rsp(); Arg* a = stackalloc Arg[5];
            byte[] yi = new byte[256], xi = new byte[N * 4], wi = new byte[64 * N / 32 * 34];
            Marshal.Copy((IntPtr)(mem + x0), xi, 0, xi.Length); Marshal.Copy((IntPtr)(mem + w8), wi, 0, wi.Length);
            fixed (byte* py = yi, px = xi, pw = wi) {
                a[0].pv = &q; a[0].len = 64; a[1].pv = pw; a[1].len = (ulong)wi.Length; a[2].pv = px; a[2].len = (ulong)xi.Length;
                a[3].pv = &r; a[3].len = 32; a[4].pv = py; a[4].len = 256;
                Must(remote_handle64_invoke(h, 0x03030200, a), "inline exec");
            }
            same = r.status == 0; for (int i = 0; i < 256; i++) same &= yi[i] == want[i];
            Check(same, "inline weights equal mapped ones");
        }
        {   // Inline ternary weights are copied to VTCM by the CPU of the DSP instead of DMA.
            const int M = 70, K = 1152; int tw = 12 << 20, ty = t + 65536; TernWeights(tw, M, K); Floats(x0, K, 1);
            Must(Exec(Op(TERN, M, K, 0, tw, x0, ty)).status, "ternary");
            Req q = Op(TERN, M, K, 0, 0, 0, 0); q.aBuf = 0; q.bBuf = 1; q.oBuf = 0; Rsp r = new Rsp(); Arg* a = stackalloc Arg[5];
            byte[] yi = new byte[M * 4], xi = new byte[K * 4], wi = new byte[TernBytes(M, K)];
            Marshal.Copy((IntPtr)(mem + x0), xi, 0, xi.Length); Marshal.Copy((IntPtr)(mem + tw), wi, 0, wi.Length);
            fixed (byte* py = yi, px = xi, pw = wi) {
                a[0].pv = &q; a[0].len = 64; a[1].pv = pw; a[1].len = (ulong)wi.Length; a[2].pv = px; a[2].len = (ulong)xi.Length;
                a[3].pv = &r; a[3].len = 32; a[4].pv = py; a[4].len = (ulong)yi.Length;
                Must(remote_handle64_invoke(h, 0x03030200, a), "inline exec");
            }
            same = r.status == 0; for (int i = 0; i < yi.Length; i++) same &= yi[i] == mem[ty + i];
            Check(same, "inline ternary weights equal mapped ones");
        }
    }

    static ulong Open() {
        ulong s; Must(remote_handle64_open(Uri, out s), "open"); return s;
    }
    static uint Map(ulong s) {
        int* q = stackalloc int[2]; uint* r = stackalloc uint[2]; Arg* a = stackalloc Arg[2];
        q[0] = fd; q[1] = SIZE; a[0].pv = q; a[0].len = 8; a[1].pv = r; a[1].len = 8;
        Must(remote_handle64_invoke(s, 0x04010100, a), "map_buf"); Must((int)r[1], "map_buf"); return r[0];
    }

    // Sessions compete for the HVX contexts, VTCM and DMA engines. None may hang or corrupt another.
    static void Sessions() {
        Say("== sessions");
        const int M = 512, N = 1024, W = 4 << 20, X = 1 << 20, Y = 2 << 20, S = 3, LOOPS = 300;
        Weights(W, M * N / 32, 34); Floats(X, N, 1);
        Must(Exec(Op(Q8, M, N, 0, W, X, Y)).status, "gemv");
        int bad = 0; int[] at = new int[S + 1]; Thread[] t = new Thread[S + 1]; ulong[] hs = new ulong[S];
        for (int i = 0; i < S; i++) hs[i] = Open();
        for (int i = 0; i < t.Length; i++) {
            int self = i; ulong s = hs[i % S]; uint map = i < S ? Map(s) : 0; int y = Y + (i + 1) * 65536;
            if (i == S) map = 0x80000000;  // the last thread shares session 0 and its first mapping
            t[i] = new Thread(delegate() {
                Req q = Op(Q8, M, N, 0, W, X, y); q.aBuf = q.bBuf = q.oBuf = map; Rsp r = new Rsp(); Arg* a = stackalloc Arg[2];
                a[0].pv = &q; a[0].len = 64; a[1].pv = &r; a[1].len = 32;
                for (int n = 0; n < LOOPS; n++, at[self] = n) {
                    for (int j = 0; j < M; j++) ((float*)(mem + y))[j] = 0;
                    if (remote_handle64_invoke(s, 0x03010100, a) != 0 || r.status != 0) { Interlocked.Increment(ref bad); continue; }
                    for (int j = 0; j < M; j++) if (((int*)(mem + y))[j] != ((int*)(mem + Y))[j]) { Interlocked.Increment(ref bad); break; }
                }
            });
            t[i].IsBackground = true;
        }
        foreach (Thread x in t) x.Start();
        bool done = true; long end = DateTime.UtcNow.Ticks + 300000000;
        foreach (Thread x in t) done &= x.Join((int)Math.Max(0, (end - DateTime.UtcNow.Ticks) / 10000));
        Check(done && bad == 0, "{0} threads on {1} sessions, {2} GEMVs each: {3} wrong, {4}", t.Length, S, LOOPS, bad, done ? "all finished" : "HUNG after " + string.Join("/", at));
        if (!done) Environment.Exit(1);
        foreach (ulong s in hs) Must(remote_handle64_close(s), "close");
        for (int i = 0; i < 40; i++) Must(remote_handle64_close(Open()), "close");
        Rsp e = Exec(Op(Q8, M, N, 0, W, X, Y + 65536)); bool same = e.status == 0;
        for (int j = 0; j < M; j++) same &= ((int*)(mem + Y + 65536))[j] == ((int*)(mem + Y))[j];
        Check(same, "still correct after 40 more open/close cycles");
    }

    static double Us(long t) { return t * 1e6 / Stopwatch.Frequency; }
    static double Pct(List<double> v, double p) { v.Sort(); return v[(int)Math.Min(v.Count - 1, v.Count * p)]; }
    static void Bench(string name, Req q, double bytes, int runs) {
        Must(Exec(q).status, name); q.flags = 3;
        List<double> host = new List<double>(), dsp = new List<double>(); double cyc = 0, us = 0;
        for (int i = 0; i < runs; i++) {
            long t = Stopwatch.GetTimestamp(); Rsp r = Exec(q); host.Add(Us(Stopwatch.GetTimestamp() - t));
            Must(r.status, name); dsp.Add(r.us); cyc += r.cycles; us += r.us;
        }
        double d = Pct(dsp, .5), hm = Pct(host, .5);
        Say("  {0,-28} dsp p50={1,5:F0} min={2,5:F0} p90={3,5:F0} us {4,6:F1} GB/s | host p50={5,5:F0} min={6,5:F0} p90={7,5:F0} us {8,6:F1} GB/s | {9:F0} MHz",
            name, d, Pct(dsp, 0), Pct(dsp, .9), bytes / d / 1e3, hm, Pct(host, 0), Pct(host, .9), bytes / hm / 1e3, us > 0 ? cyc / us : 0);
    }
    static void Benchmarks(int runs) {
        Say("== benchmarks ({0} runs)", runs);
        int w = 1 << 20, x = 80 << 20, y = 81 << 20;
        Weights(w, 73728 * 32, 34); Floats(x, 8192, 1); Floats(82 << 20, 1 << 20, 1);
        Bench("ping", Op(PING, 0, 0, 0, 0, 0, 0), 0, runs);
        Bench("gemv_q8_0 256x1024", Op(Q8, 256, 1024, 0, w, x, y), 256 * 32 * 34, runs);
        Bench("gemv_q8_0 2048x4096", Op(Q8, 2048, 4096, 0, w, x, y), 2048 * 128 * 34, runs);
        Bench("gemv_q8_0 16384x4096", Op(Q8, 16384, 4096, 0, w, x, y), 16384.0 * 128 * 34, runs);
        Bench("gemv_q8_0 4096x2560", Op(Q8, 4096, 2560, 0, w, x, y), 4096 * 80 * 34, runs);
        Bench("gemv_q4_0 2048x4096", Op(Q4, 2048, 4096, 0, w, x, y), 2048 * 128 * 18, runs);
        Bench("gemv_q4_0 16384x4096", Op(Q4, 16384, 4096, 0, w, x, y), 16384.0 * 128 * 18, runs);
        foreach (int[] s in new int[][] { new int[] { 19968, 6656 }, new int[] { 6656, 19968 }, new int[] { 4096, 6656 }, new int[] { 6656, 4096 } }) {
            TernWeights(w, s[0], s[1]); Floats(x, s[1], 1);
            Bench("tern_puli_gemv " + s[0] + "x" + s[1], Op(TERN, (uint)s[0], (uint)s[1], 0, w, x, y), TernBytes(s[0], s[1]), runs);
        }
        Bench("matmul_f32 16x64x256", Op(MATMUL, 16, 64, 256, 82 << 20, (82 << 20) + 65536, y), 64 * 256 * 4, runs);
        Bench("matmul_f32 128x256x1024", Op(MATMUL, 128, 256, 1024, 82 << 20, (82 << 20) + 524288, y), 256 * 1024 * 4, runs);

        Req[] ops = new Req[32];
        for (int i = 0; i < ops.Length; i++) { ops[i] = Op(Q8, 256, 1024, 0, w + i * 278528, x, y + i * 1024); ops[i].flags = 3; }
        List<double> single = new List<double>(), batch = new List<double>(), dsp = new List<double>();
        for (int r = 0; r < Math.Max(5, runs / 5); r++) {
            long t = Stopwatch.GetTimestamp(); foreach (Req q in ops) Must(Exec(q).status, "op"); single.Add(Us(Stopwatch.GetTimestamp() - t));
            Batch b; t = Stopwatch.GetTimestamp(); Must(ExecBatch(ops, ops.Length * 64, out b), "batch"); batch.Add(Us(Stopwatch.GetTimestamp() - t));
            Must(b.status, "batch op"); dsp.Add(b.us);
        }
        Say("  32 x gemv_q8_0 256x1024: 32 calls {0:F0} us, 1 batch {1:F0} us (dsp {2:F0} us), {3:F1}x", Pct(single, .5), Pct(batch, .5), Pct(dsp, .5), Pct(single, .5) / Pct(batch, .5));
    }

    public static int Run(string dll, int runs, bool benchOnly, bool sessionsOnly) {
        if (LoadLibraryExW(dll, IntPtr.Zero, 8) == IntPtr.Zero) throw new Exception("cannot load " + dll);
        int* dom = stackalloc int[2]; dom[0] = 3; dom[1] = 1;
        Must(remote_session_control(2, dom, 8), "unsigned PD");
        h = Open();
        try {
            mem = rpcmem_alloc(25, 1, SIZE); fd = rpcmem_to_fd(mem);
            Must(fastrpc_mmap(3, fd, mem, 0, (UIntPtr)SIZE, 3), "fastrpc_mmap");
            id = Map(h);
            if (!benchOnly && !sessionsOnly) Correctness();
            if (!benchOnly) Sessions();
            if (!sessionsOnly) Benchmarks(runs);
            uint* mq = stackalloc uint[2]; uint* mr = stackalloc uint[2]; Arg* a = stackalloc Arg[2];
            mq[0] = id; mq[1] = 0; a[0].pv = mq; a[0].len = 8; a[1].pv = mr; a[1].len = 8;
            Must(remote_handle64_invoke(h, 0x05010100, a), "unmap_buf"); Must((int)mr[0], "unmap_buf");
            fastrpc_munmap(3, fd, mem, (UIntPtr)SIZE); rpcmem_free(mem);
        } finally { Must(remote_handle64_close(h), "close"); }
        Say(failures == 0 ? "PASS" : "FAILED: {0} checks", failures);
        return failures == 0 ? 0 : 1;
    }
}
'@

$options = New-Object System.CodeDom.Compiler.CompilerParameters
$options.CompilerOptions = "/unsafe /optimize+"
[void]$options.ReferencedAssemblies.Add("System.dll")
Add-Type -TypeDefinition $source -CompilerParameters $options
exit [Skel]::Run($dll, $Runs, $BenchOnly, $SessionsOnly)
