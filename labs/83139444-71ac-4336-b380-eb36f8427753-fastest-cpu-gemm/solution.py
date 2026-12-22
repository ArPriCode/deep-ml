# --- cell 1 ---
import re


def parse_program(text):
    tok_re = re.compile(
        r"\(|\)|\[|\]|%[A-Za-z_]\w*|[A-Za-z_]\w*=[^\s()\[\]]+|-?\d+\.\d*(?:e-?\d+)?|-?\d+|[A-Za-z_]\w*|:"
    )
    env = {}

    def contiguous(shape):
        st, acc = [], 1
        for s in reversed(shape):
            st.append(acc)
            acc *= s
        return list(reversed(st))

    def parse_expr(toks, i):
        t = toks[i]
        if t == "(":
            v, i = parse_expr(toks, i + 1)
            return v, i + 1
        if t == "[":
            j, out = i + 1, []
            while toks[j] != "]":
                out.append(int(toks[j]))
                j += 1
            return out, j + 1
        if t.startswith("%"):
            return env[t], i + 1
        if re.match(r"-?\d", t):
            return float(t), i + 1
        op, i, args, attrs = t, i + 1, [], {}
        while i < len(toks) and toks[i] not in (")",):
            if toks[i] == ":":
                i += 1
                continue
            if "=" in toks[i]:
                k, v = toks[i].split("=", 1)
                attrs[k] = v
                i += 1
                continue
            v, i = parse_expr(toks, i)
            args.append(v)
        return apply(op, args, attrs), i

    def apply(op, args, attrs):
        if op == "buffer":
            return {"kind": "view", "slot": int(attrs["slot"]), "shape": [int(args[0])], "strides": [1]}
        if op == "reshape":
            v, shape = args
            return dict(v, shape=list(shape), strides=contiguous(shape))
        if op == "permute":
            v, order = args
            return dict(v, shape=[v["shape"][o] for o in order], strides=[v["strides"][o] for o in order])
        if op == "expand":
            v, shape = args
            return dict(v, shape=list(shape), strides=[st if s == n else 0 for s, n, st in zip(v["shape"], shape, v["strides"])])
        return {"kind": op, "args": args, "attrs": attrs}

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, rhs = [x.strip() for x in line.split("=", 1)]
        env[name], _ = parse_expr(tok_re.findall(rhs), 0)

    store = env["%result"]
    dst, val = store["args"]
    out_shape = dst["shape"]
    epi = val["kind"] == "max"
    a_v, b_v = env["%a"], env["%b"]

    if len(out_shape) == 3:
        batch, M, N = out_shape
        K = a_v["shape"][0]
        a_s = (a_v["strides"][1], a_v["strides"][2], a_v["strides"][0])
        b_s = (b_v["strides"][1], b_v["strides"][0], b_v["strides"][3])
    else:
        batch = 0
        M, N = out_shape
        K = a_v["shape"][0]
        a_s = (0, a_v["strides"][1], a_v["strides"][0])
        b_s = (0, b_v["strides"][0], b_v["strides"][2])

    bias_n = val["args"][0]["args"][1]["strides"][-1] if epi else 0
    return {"M": M, "N": N, "K": K, "batch": batch, "epi": epi, "a": a_s, "b": b_s, "bias_n": bias_n}


def _emit_c(info, mc, nc, kc):
    M, N, K = info["M"], info["N"], info["K"]
    B = info["batch"] if info["batch"] > 0 else 1
    epi = 1 if info["epi"] else 0
    sa_b, sa_m, sa_k = info["a"]
    sb_b, sb_k, sb_n = info["b"]
    bn = info["bias_n"]
    return f"""#include <immintrin.h>
#include <stddef.h>
#define M_DIM {M}
#define N_DIM {N}
#define K_DIM {K}
#define B_DIM {B}
#define SA_B {sa_b}
#define SA_M {sa_m}
#define SA_K {sa_k}
#define SB_B {sb_b}
#define SB_K {sb_k}
#define SB_N {sb_n}
#define BIAS_N {bn}
#define HAS_EPI {epi}
#define MC {mc}
#define NC {nc}
#define KC {kc}

static inline void pack_B(const float *B, float *pB, int kc, int nc) {{
    int j = 0;
    for (; j + 16 <= nc; j += 16)
        for (int p = 0; p < kc; ++p) {{
            const float *bp = B + (size_t)p * SB_K + (size_t)j * SB_N;
#if SB_N == 1
            _mm256_storeu_ps(pB, _mm256_loadu_ps(bp));
            _mm256_storeu_ps(pB + 8, _mm256_loadu_ps(bp + 8));
#else
            for (int jj = 0; jj < 16; ++jj) pB[jj] = bp[(size_t)jj * SB_N];
#endif
            pB += 16;
        }}
    if (j < nc) {{
        int w = nc - j;
        for (int p = 0; p < kc; ++p) {{
            const float *bp = B + (size_t)p * SB_K + (size_t)j * SB_N;
            for (int jj = 0; jj < w; ++jj) pB[jj] = bp[(size_t)jj * SB_N];
            for (int jj = w; jj < 16; ++jj) pB[jj] = 0.0f;
            pB += 16;
        }}
    }}
}}

static inline void pack_A(const float *A, float *pA, int mc, int kc) {{
    int i = 0;
    for (; i + 6 <= mc; i += 6)
        for (int p = 0; p < kc; ++p) {{
            const float *ap = A + (size_t)i * SA_M + (size_t)p * SA_K;
            for (int ii = 0; ii < 6; ++ii) pA[ii] = ap[(size_t)ii * SA_M];
            pA += 6;
        }}
    if (i < mc) {{
        int h = mc - i;
        for (int p = 0; p < kc; ++p) {{
            const float *ap = A + (size_t)i * SA_M + (size_t)p * SA_K;
            for (int ii = 0; ii < h; ++ii) pA[ii] = ap[(size_t)ii * SA_M];
            for (int ii = h; ii < 6; ++ii) pA[ii] = 0.0f;
            pA += 6;
        }}
    }}
}}

static inline void uk_6x16(int kc, const float *pA, const float *pB, float *C, int fk, int lk, const float *bias) {{
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (fk) {{
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
    }} else {{
        c00 = _mm256_loadu_ps(C); c01 = _mm256_loadu_ps(C + 8);
        c10 = _mm256_loadu_ps(C + N_DIM); c11 = _mm256_loadu_ps(C + N_DIM + 8);
        c20 = _mm256_loadu_ps(C + 2 * N_DIM); c21 = _mm256_loadu_ps(C + 2 * N_DIM + 8);
        c30 = _mm256_loadu_ps(C + 3 * N_DIM); c31 = _mm256_loadu_ps(C + 3 * N_DIM + 8);
        c40 = _mm256_loadu_ps(C + 4 * N_DIM); c41 = _mm256_loadu_ps(C + 4 * N_DIM + 8);
        c50 = _mm256_loadu_ps(C + 5 * N_DIM); c51 = _mm256_loadu_ps(C + 5 * N_DIM + 8);
    }}
    for (int p = 0; p < kc; ++p) {{
        __m256 b0 = _mm256_loadu_ps(pB), b1 = _mm256_loadu_ps(pB + 8);
        __m256 a;
        a = _mm256_broadcast_ss(pA); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(pA + 1); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(pA + 2); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(pA + 3); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(pA + 4); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(pA + 5); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
        pA += 6; pB += 16;
    }}
#if HAS_EPI
    if (lk) {{
        __m256 z = _mm256_setzero_ps();
        __m256 bv0 = BIAS_N == 1 ? _mm256_loadu_ps(bias) : _mm256_set1_ps(bias[0]);
        __m256 bv1 = BIAS_N == 1 ? _mm256_loadu_ps(bias + 8) : bv0;
        c00 = _mm256_max_ps(_mm256_add_ps(c00, bv0), z); c01 = _mm256_max_ps(_mm256_add_ps(c01, bv1), z);
        c10 = _mm256_max_ps(_mm256_add_ps(c10, bv0), z); c11 = _mm256_max_ps(_mm256_add_ps(c11, bv1), z);
        c20 = _mm256_max_ps(_mm256_add_ps(c20, bv0), z); c21 = _mm256_max_ps(_mm256_add_ps(c21, bv1), z);
        c30 = _mm256_max_ps(_mm256_add_ps(c30, bv0), z); c31 = _mm256_max_ps(_mm256_add_ps(c31, bv1), z);
        c40 = _mm256_max_ps(_mm256_add_ps(c40, bv0), z); c41 = _mm256_max_ps(_mm256_add_ps(c41, bv1), z);
        c50 = _mm256_max_ps(_mm256_add_ps(c50, bv0), z); c51 = _mm256_max_ps(_mm256_add_ps(c51, bv1), z);
    }}
#else
    (void)lk; (void)bias;
#endif
    _mm256_storeu_ps(C, c00); _mm256_storeu_ps(C + 8, c01);
    _mm256_storeu_ps(C + N_DIM, c10); _mm256_storeu_ps(C + N_DIM + 8, c11);
    _mm256_storeu_ps(C + 2 * N_DIM, c20); _mm256_storeu_ps(C + 2 * N_DIM + 8, c21);
    _mm256_storeu_ps(C + 3 * N_DIM, c30); _mm256_storeu_ps(C + 3 * N_DIM + 8, c31);
    _mm256_storeu_ps(C + 4 * N_DIM, c40); _mm256_storeu_ps(C + 4 * N_DIM + 8, c41);
    _mm256_storeu_ps(C + 5 * N_DIM, c50); _mm256_storeu_ps(C + 5 * N_DIM + 8, c51);
}}

static inline void uk_edge(int mr, int nr, int kc, const float *pA, const float *pB, float *C, int fk, int lk, const float *bias) {{
    float t[96];
    for (int i = 0; i < mr; ++i)
        for (int j = 0; j < nr; ++j)
            t[i * 16 + j] = fk ? 0.0f : C[i * N_DIM + j];
    for (int p = 0; p < kc; ++p) {{
        for (int i = 0; i < mr; ++i)
            for (int j = 0; j < nr; ++j)
                t[i * 16 + j] += pA[i] * pB[j];
        pA += 6; pB += 16;
    }}
    for (int i = 0; i < mr; ++i)
        for (int j = 0; j < nr; ++j) {{
            float v = t[i * 16 + j];
#if HAS_EPI
            if (lk) {{ v += bias[j * BIAS_N]; if (v < 0.0f) v = 0.0f; }}
#else
            (void)lk; (void)bias;
#endif
            C[i * N_DIM + j] = v;
        }}
}}

void kernel(float **bufs) {{
    float *Ca = bufs[0];
    const float *Aa = bufs[1], *Ba = bufs[2];
    const float *bia = HAS_EPI ? bufs[3] : NULL;
    static float pA[(MC + 6) * KC], pB[(NC + 16) * KC];
    for (int b = 0; b < B_DIM; ++b) {{
        const float *A = Aa + (size_t)b * SA_B, *B = Ba + (size_t)b * SB_B;
        float *C = Ca + (size_t)b * M_DIM * N_DIM;
        for (int j0 = 0; j0 < N_DIM; j0 += NC) {{
            int nc = j0 + NC <= N_DIM ? NC : N_DIM - j0;
            for (int k0 = 0; k0 < K_DIM; k0 += KC) {{
                int kc = k0 + KC <= K_DIM ? KC : K_DIM - k0;
                int fk = (k0 == 0), lk = (k0 + kc == K_DIM);
                pack_B(B + (size_t)k0 * SB_K + (size_t)j0 * SB_N, pB, kc, nc);
                for (int i0 = 0; i0 < M_DIM; i0 += MC) {{
                    int mc = i0 + MC <= M_DIM ? MC : M_DIM - i0;
                    pack_A(A + (size_t)i0 * SA_M + (size_t)k0 * SA_K, pA, mc, kc);
                    for (int jr = 0; jr < nc; jr += 16) {{
                        int nr = jr + 16 <= nc ? 16 : nc - jr;
                        const float *pb = pB + (size_t)jr * kc;
                        const float *bp = HAS_EPI ? (bia + (size_t)(j0 + jr) * BIAS_N) : NULL;
                        for (int ir = 0; ir < mc; ir += 6) {{
                            int mr = ir + 6 <= mc ? 6 : mc - ir;
                            const float *pa = pA + (size_t)ir * kc;
                            float *cp = C + (size_t)(i0 + ir) * N_DIM + j0 + jr;
                            if (mr == 6 && nr == 16) uk_6x16(kc, pa, pb, cp, fk, lk, bp);
                            else uk_edge(mr, nr, kc, pa, pb, cp, fk, lk, bp);
                        }}
                    }}
                }}
            }}
        }}
    }}
}}
"""


def codegen(program, bench):
    info = parse_program(program)
    best_src = _emit_c(info, 96, 256, 128)
    best_t = float("inf")
    for mc, nc, kc in ((96, 256, 128), (120, 256, 192), (72, 128, 256)):
        src = _emit_c(info, mc, nc, kc)
        try:
            t = bench(src)
            if t < best_t:
                best_t, best_src = t, src
        except RuntimeError:
            break
        except ValueError:
            continue
    return best_src