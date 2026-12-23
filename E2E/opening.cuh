#pragma once
#include "rounds.cuh"

struct G2 {
    uint64_t words[36];
};
struct G2Affine {
    uint64_t words[24];
};
struct GT {
    uint64_t words[72];
};
extern "C" {
const G2 *blst_p2_generator();
void blst_p2_mult(G2 *, const G2 *, const unsigned char *, size_t);
void blst_p2_to_affine(G2Affine *, const G2 *);
void blst_p1_to_affine(Affine *, const Point *);
void blst_miller_loop(GT *, const G2Affine *, const Affine *);
int blst_fp12_finalverify(const GT *, const GT *);
int blst_p1_in_g1(const Point *);
}
struct Claim {
    Point commitment, witness;
    F point, value;
    bool check() const {
        if (!blst_p1_in_g1(&commitment) || !blst_p1_in_g1(&witness))
            return false;
        auto lhs = add(commitment, mul(G(), -value));
        // e(C - yG + xW, G2) = e(W, [tau]G2).
        lhs = add(lhs, mul(witness, point));
        G2 key;
        unsigned char two[32] = {2};
        blst_p2_mult(&key, blst_p2_generator(), two, 2);
        G2Affine g2, tau;
        Affine left, right;
        GT a, b;
        blst_p2_to_affine(&g2, blst_p2_generator());
        blst_p2_to_affine(&tau, &key);
        blst_p1_to_affine(&left, &lhs);
        blst_p1_to_affine(&right, &witness);
        blst_miller_loop(&a, &g2, &left);
        blst_miller_loop(&b, &tau, &right);
        return blst_fp12_finalverify(&a, &b);
    }
};
__global__ void axpy(D *out, const D *in, const D *scale) {
    int i = tid();
    out[i] += in[i] * (*scale);
}
__global__ void seed_div(D *chunk, D *aux, int size) {
    aux[2] = chunk[0];
    chunk[size - 1] += aux[0] * aux[1];
}
__global__ void update_div(D *chunk, D *aux, int size) {
    chunk[size - 1] = aux[1];
    aux[1] = aux[2] + chunk[0] * aux[0];
}
struct Term {
    Poly poly;
    F coeff;
};
struct OpeningTerm {
    Poly poly;
    Point comm;
    F value;
};
struct Linear {
    F constant, high, x, z, u, h1, t[8], expected;
};
struct Example : Prover {
    using Prover::Prover;
    F at[NUM]{}, next[NUM]{}, z;
    Linear lin{};
    Point lc{};
    Claim aw{}, saw{};
    Poly sig[3];
    void sum(Poly out, const std::vector<Term> &terms,
             std::vector<std::pair<size_t, F>> single = {}) {
        D *buf = arena.tmp(0, 2 * small + 64);
        D *tmp = buf + small;
        D *scalars = tmp + small;
        std::vector<F> weights;
        for (auto &t : terms)
            weights.push_back(t.coeff);
        if (!weights.empty())
            CUDA_CHECK(
                cudaMemcpy(scalars, weights.data(), 32 * weights.size(), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < n; i += small) {
            CUDA_CHECK(cudaMemset(buf, 0, small * 32));
            for (auto &kv : single)
                if (kv.first >= i && kv.first < i + small)
                    put1(buf + kv.first - i, kv.second);
            for (size_t j = 0; j < terms.size(); j++) {
                auto a = terms[j].poly;
                D *src = a.p + i;
                if (!a.gpu) {
                    cp(tmp, src, small * 32);
                    src = tmp;
                }
                axpy<<<grid(small), threads>>>(buf, src, scalars + j);
            }
            cp(out.p + i, buf, 32 * small);
        }
        sync();
    }
    // Reuse the same powers for all polynomials at a given point.
    void evaluations(F x, F *result, std::initializer_list<int> ids) {
        D *powers = arena.tmp(0, 2 * small + 1), *buf = powers + small, *arg = buf + small;
        put1(arg, x);
        cuda::poly_eval_cuda_(view(arg, 32), view(powers, small * 32), small, 0);
        F step = power(x, small);
        for (int k : ids) {
            F y = val(0);
            for (size_t end = n; end > 0; end -= small) {
                auto a = poly[k];
                D *src = a.p + end - small;
                if (!a.gpu) {
                    cp(buf, src, small * 32);
                    src = buf;
                }
                auto res = cuda::poly_reduce_cuda(view(powers, 32 * small), view(src, 32 * small));
                y = y * step + load1((D *)res.mutable_gpu_data());
            }
            result[k] = y;
        }
    }
    void linearise() {
        z = transcript.challenge("z");
        evaluations(z, at, {A, B, C, D4, FQ, H1, H2, T});
        evaluations(z * p.om, next, {Z, U, H1, T, A, B, D4});
        F a = at[A], b = at[B], c = at[C], d = at[D4], zn = power(z, n), zh = zn - p.one;
        F l = zh * p.ninv / (z - p.one), q = power(z, n - 1), s = p.sep, ss = s * s;
        F f = at[FQ], e = p.eps * (p.one + p.delta), t = at[T], h = at[H2];
        F left = p.seventeen * p.invom * z, right = p.seven * z, out = p.thirteen * z;
        F id = (a + p.beta * z + p.gamma) * (b + p.beta * right + p.gamma) *
               (c + p.beta * out + p.gamma) * (d + p.beta * p.seventeen * z + p.gamma);
        F copy = p.alpha * next[Z] * (a + p.beta * left + p.gamma) *
                 (b + p.beta * right + p.gamma) * (c + p.beta * out + p.gamma);
        F den = ss * next[U] * (e + h + p.delta * next[H1]);
        lin.constant = q * (a * b - c) + s * (a + p.zeta * (b + p.zeta * (c + p.zeta * d)) - f);
        lin.high = q * power(a, 5);
        lin.x = -copy * p.beta * p.om;
        lin.z = p.alpha * (id + p.alpha * l);
        lin.u = ss * ((p.one + p.delta) * (p.eps + f) * (e + t + p.delta * next[T]) + s * l);
        lin.h1 = -den;
        lin.expected = copy * (d + p.gamma) + p.alpha * p.alpha * l + den * (e + p.delta * h) +
                       ss * s * l - z * z;
        std::vector<Term> terms = {{poly[Z], lin.z}, {poly[U], lin.u}, {poly[H1], lin.h1}};
        for (int j = 0; j < 8; j++) {
            lin.t[j] = -zh * power(zn, j);
            terms.push_back({pieces[j], lin.t[j]});
        }
        sum(linear, terms, {{0, lin.constant}, {1, lin.x}, {n - 1, lin.high}});
        auto push = [&](const char *key, F f) { transcript.append(key, f); };
        push("a_eval", a);
        push("b_eval", b);
        push("c_eval", c);
        push("d_eval", d);
        push("left_sig_eval", left);
        push("right_sig_eval", right);
        push("out_sig_eval", out);
        push("perm_eval", next[Z]);
        push("f_eval", f);
        push("q_lookup_eval", p.one);
        push("lookup_perm_eval", next[U]);
        push("h_1_eval", at[H1]);
        push("h_1_next_eval", next[H1]);
        push("h_2_eval", h);
        push("q_arith_eval", q);
        push("q_c_eval", val(0));
        push("q_l_eval", val(0));
        push("q_r_eval", val(0));
        push("q_hl_eval", q);
        push("q_hr_eval", val(0));
        push("q_h4_eval", val(0));
        push("a_next_eval", next[A]);
        push("b_next_eval", next[B]);
        push("d_next_eval", next[D4]);
    }
    // Synthetic division from high to low. The artifact takes c=-x in X+c.
    // The next segment receives the previous segment's full Horner remainder.
    Point divide(F x, F y) {
        D *buf = arena.tmp(0, small + 4);
        D *aux = buf + small;
        put1(aux, x);
        put1(aux + 1, val(0));
        put1(aux + 3, -x);
        for (size_t end = n; end > 0; end -= small) {
            cp(buf, aggregate.p + end - small, small * 32);
            seed_div<<<1, 1>>>(buf, aux, small);
            poly_div_poly(view(buf, 32 * small), view(aux + 3, 32));
            update_div<<<1, 1>>>(buf, aux, small);
            cp(aggregate.p + end - small, buf, 32 * small);
        }
        F actual = load1(aux + 1);
        if (actual != y) {
            std::cerr << "expected remainder " << y << " got " << actual << std::endl;
            throw std::runtime_error("opening remainder mismatch");
        }
        return commit(aggregate);
    }
    Claim open(std::vector<OpeningTerm> v, F x, F challenge) {
        std::vector<Term> terms;
        F w = p.one, y = val(0);
        Point com{};
        for (auto &e : v) {
            terms.push_back({e.poly, w});
            y += w * e.value;
            com = add(com, mul(e.comm, w));
            w *= challenge;
        }
        sum(aggregate, terms);
        return {com, divide(x, y), x, y};
    }
    void openings() {
        F v = transcript.challenge("aggregate_witness");
        lc = commit(linear);
        std::vector<OpeningTerm> first = {{linear, lc, lin.expected}};
        int j = 0;
        for (F k : std::array<F, 3>{F(p.seventeen * p.invom), p.seven, p.thirteen}) {
            sig[j] = expanded[j];
            sum(sig[j], {}, {{1, k}});
            Point c = commit(sig[j]);
            require(eq(c, mul(G(), k * val(2))), "sigma commitment mismatch");
            first.push_back({sig[j], c, k * z});
            j++;
        }
        size_t index = 0;
        auto openingCommit = [&](int id) {
            require(index < earlyIds.size() && earlyIds[index] == id, "opening order mismatch");
            return early[index++];
        };
        for (int k : {FQ, H2, T}) {
            if (k == T)
                commits[T] = openingCommit(T);
            else
                require(eq(openingCommit(k), commits[k]), "repeated commitment mismatch");
            first.push_back({poly[k], commits[k], at[k]});
        }
        for (int k : {A, B, C, D4})
            first.push_back({poly[k], commits[k], at[k]});
        aw = open(first, z, v);
        v = transcript.challenge("aggregate_witness");
        std::vector<OpeningTerm> second;
        for (int k : {Z, A, B, D4, H1, U, T}) {
            require(eq(openingCommit(k), commits[k]), "shifted commitment mismatch");
            second.push_back({poly[k], commits[k], next[k]});
        }
        saw = open(second, z * p.om, v);
    }
    void verify() {
        Point expected = mul(G(), lin.constant + lin.x * val(2) + lin.high * power(val(2), n - 1));
        expected = add(expected, mul(commits[Z], lin.z));
        expected = add(expected, mul(commits[U], lin.u));
        expected = add(expected, mul(commits[H1], lin.h1));
        for (int i = 0; i < 8; i++)
            expected = add(expected, mul(tc[i], lin.t[i]));
        require(eq(lc, expected), "linearisation commitment mismatch");
        require(aw.check() && saw.check(), "KZG pairing mismatch");
        Claim bad = aw;
        bad.value += p.one;
        require(!bad.check(), "tampered opening was accepted");
        require(commitments == 33, "unexpected MSM count");
    }
    double prove() {
        sync();
        auto t = Clock::now();
        wires();
        sync();
        t1 = elapsed(t);
        lookup();
        sync();
        t2 = elapsed(t) - t1;
        permutation();
        sync();
        t3 = elapsed(t) - t1 - t2;
        quotient_round();
        sync();
        t4 = elapsed(t) - t1 - t2 - t3;
        linearise();
        openings();
        sync();
        double total = elapsed(t);
        t5 = total - t1 - t2 - t3 - t4;
        return total;
    }
};
