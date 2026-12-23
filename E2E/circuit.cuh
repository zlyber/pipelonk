#pragma once
#include "transforms.cuh"
enum Id { A, B, C, D4, FQ, T, H1, H2, Z, U, L1, PI, NUM };
struct ParamsHost {
    F one, seven, thirteen, seventeen, om, invom, ninv, zeta, beta, gamma, delta, eps, alpha, sep;
    F vanish[8], invvanish[8], mix[8];
};
struct ParamsGPU {
    D one, seven, thirteen, seventeen, om, invom, ninv, zeta, beta, gamma, delta, eps, alpha, sep;
    D vanish[8], invvanish[8], mix[8];
};
static_assert(sizeof(ParamsHost) == sizeof(ParamsGPU));
struct Pointers {
    D *v[NUM];
};
__device__ inline D fifth(D a) {
    D b = a * a;
    return b * b * a;
}
__device__ inline D compress4(D a, D b, D c, D d, D z) {
    return a + z * (b + z * (c + z * d));
}

// A is supplied by the artifact. For x in H, B=x is a unique lookup tag.
// D(x)=A(omega*x), so the permutation swaps A_i with D_(i-1).
// q_m=1, q_o=-1, q_arith=q_hl=X^(N-1), PI=X^2, q_lookup=1.
__global__ void witness(D *a, D *b, D *c, D *d, int off, int mask, Domain dom) {
    int i = tid(), j = off + i;
    D x = dom.w.get(8 * j);
    b[i] = x;
    c[i] = a[i] * x + dom.wi.get(8 * j) * fifth(a[i]) + x * x * x;
    d[i] = a[i + 1];
}
__global__ void constants(D *l, D *pi, int start, const ParamsGPU *p) {
    int i = tid();
    D zero;
    zero.zero();
    l[i] = p->ninv;
    pi[i] = (i + start == 2) ? p->one : zero;
}
__device__ inline D id_prod(D a, D b, D c, D d, D x, const ParamsGPU &p) {
    D t = p.beta * x;
    return (a + t + p.gamma) * (b + p.seven * t + p.gamma) * (c + p.thirteen * t + p.gamma) *
           (d + p.seventeen * t + p.gamma);
}
__device__ inline D sigma_prod(D a, D b, D c, D d, D x, const ParamsGPU &p) {
    D t = p.beta * x;
    return (a + p.seventeen * p.invom * t + p.gamma) * (b + p.seven * t + p.gamma) *
           (c + p.thirteen * t + p.gamma) * (d + p.om * t + p.gamma);
}
__device__ inline D look_num(D f, D t, D tn, const ParamsGPU &p) {
    D e = p.one + p.delta;
    return e * (p.eps + f) * (p.eps * e + t + p.delta * tn);
}
__device__ inline D look_den(D h, D h2, D hn, const ParamsGPU &p) {
    D e = p.eps * (p.one + p.delta);
    return (e + h + p.delta * h2) * (e + h2 + p.delta * hn);
}
__global__ void ratios(D *out, Pointers v, int start, Domain dom, const ParamsGPU *pp,
                       bool lookup) {
    int i = tid();
    const auto &p = *pp;
    D num, den;
    if (lookup) {
        D f = v.v[FQ][i], t = v.v[T][i], tn = v.v[T][i + 1];
        num = look_num(f, t, tn, p);
        den = look_den(v.v[H1][i], v.v[H2][i], v.v[H1][i + 1], p);
    } else {
        D x = dom.w.get(8 * (start + i)), a = v.v[A][i], b = v.v[B][i], c = v.v[C][i],
          d = v.v[D4][i];
        num = id_prod(a, b, c, d, x, p);
        den = sigma_prod(a, b, c, d, x, p);
    }
    out[i] = num * den.reciprocal();
}
__global__ void scale_scan(D *a, D *carry) {
    a[tid()] *= *carry;
}
__global__ void end_scan(D *carry, D *a, D *last, int n) {
    *carry = a[n - 1] * (*last);
}

// Layout inside an LDE-2 tile is [k,s], representing index k+s*H.
// Advancing one row in H_N advances 8 positions in the 8N evaluation domain.
__global__ void quotient(D *out, Pointers v, int start, int H, int K, int j, Domain dom,
                         const ParamsGPU *pp) {
    int i = tid(), k = start + i / K, s = i % K;
    int next = i + K;
    if (k == H - 1)
        next = next - s + ((s + 1) & (K - 1));
    const auto &p = *pp;
    unsigned index = 8 * (k + s * H) + j;
    D x = dom.g.get(1) * dom.w.get(index);
    // x^(N-1) = x^N / x; x^N is constant within this coset.
    D q = (p.vanish[j] + p.one) * dom.gi.get(1) * dom.wi.get(index);
    D a = v.v[A][i], b = v.v[B][i], c = v.v[C][i], d = v.v[D4][i];
    D z = v.v[Z][i], u = v.v[U][i], l = v.v[L1][i];
    D gate = q * (a * b + q * fifth(a) - c) + v.v[PI][i];
    D perm =
        p.alpha * (z * id_prod(a, b, c, d, x, p) - v.v[Z][next] * sigma_prod(a, b, c, d, x, p)) +
        p.alpha * p.alpha * l * (z - p.one);
    D f = v.v[FQ][i];
    D look = p.sep * (compress4(a, b, c, d, p.zeta) - f) +
             p.sep * p.sep *
                 (u * look_num(f, v.v[T][i], v.v[T][next], p) -
                  v.v[U][next] * look_den(v.v[H1][i], v.v[H2][i], v.v[H1][next], p) +
                  p.sep * l * (u - p.one));
    out[i] = (gate + perm + look) * p.invvanish[j];
}
// Invert the eight evaluations of sum_l T_l(X)*(X^N)^l at X^N=g^N*omega_8^j.
__global__ void unmix(Pointers p, const ParamsGPU *c, Domain dom) {
    int i = tid();
    D a[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
        a[__brev((unsigned)j) >> 29] = p.v[j][i];
#pragma unroll
    for (int m = 1; m < 8; m *= 2) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int k = j + (j & -m);
            D u = a[k], v = a[k + m] * dom.invSmall[(j & (m - 1)) * (512 / m)];
            a[k] = u + v;
            a[k + m] = u - v;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
        p.v[j][i] = a[j] * c->mix[j];
}
