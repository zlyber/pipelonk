#pragma once
#include "circuit.cuh"
#include "groups.cuh"
struct Prover {
    size_t n, small, qsize, slot, msmOffset;
    Transforms tr;
    MSM msm;
    Streams streams;
    Arena arena;
    ParamsHost p{};
    ParamsGPU *dev;
    Poly srs, poly[NUM], expanded[NUM], pieces[8], temp, linear, aggregate;
    Poly eval[NUM];
    Point commits[NUM]{}, tc[8]{};
    // The opening polynomials are fixed before the quotient round. Keep
    // both commitments to T so the reference checks still run at opening.
    static constexpr std::array<int, 10> earlyIds{FQ, H2, T, Z, A, B, D4, H1, U, T};
    std::array<Point, 10> early{};
    Transcript transcript;
    size_t commitments = 0;
    double t1, t2, t3, t4, t5;
    Prover(Plan cfg, const Affine *key, const F *input)
        : n(size_t(1) << cfg.logn), small(std::min(n, 32 * MiB / 32)),
          qsize(std::min(n, MiB / 32 * std::min(cfg.quot, cfg.lde2 ? cfg.lde2 : cfg.quot))),
          slot(15 * (qsize + 1024)), msmOffset(std::max(2 * n, 2 * slot)), tr(cfg),
          msm(cfg.msm ? cfg.msm * MiB / 32 : n, cfg.logn == 26 && cfg.gb == 8),
          arena(cfg.gb * GiB, 32 * std::max(msmOffset + msm.scratch(), 10 * small + 4096),
                38 * n * 32) {
        CUDA_CHECK(cudaMalloc(&dev, sizeof(p)));
        p.one = val(1);
        p.seven = val(7);
        p.thirteen = val(13);
        p.seventeen = val(17);
        p.om = root(cfg.logn);
        p.invom = 1 / p.om;
        p.ninv = 1 / val(n);
        for (int i = 0; i < 8; i++) {
            p.vanish[i] = power(p.seven, n) * power(root(3), i) - p.one;
            p.invvanish[i] = 1 / p.vanish[i];
            p.mix[i] = 1 / (val(8) * power(p.seven, n * i));
        }
        upload();
        srs = arena.alloc(3 * n);
        require(srs.gpu || msm.streamKey, "not enough space for the resident MSM key");
        for (auto &a : poly)
            a = arena.alloc(n);
        for (auto &a : expanded)
            a = arena.alloc(n);
        for (auto &a : pieces)
            a = arena.alloc(n);
        temp = arena.alloc(n);
        linear = arena.alloc(n);
        aggregate = arena.alloc(n);
        // Wire and lookup evaluations die before the quotient chunks are written.
        for (int i = 0; i < 8; i++)
            eval[i] = pieces[i];
        eval[Z] = expanded[Z];
        eval[U] = expanded[U];
        if (srs.gpu)
            CUDA_CHECK(cudaMemcpy(srs.p, key, 96 * n, cudaMemcpyHostToDevice));
        else
            memcpy(srs.p, key, 96 * n);
        reset(input);
    }
    void reset(const F *input) {
        commitments = 0;
        transcript.data.clear();
        if (eval[A].gpu)
            CUDA_CHECK(cudaMemcpy(eval[A].p, input, 32 * n, cudaMemcpyHostToDevice));
        else
            memcpy(eval[A].p, input, 32 * n);
        prepare();
    }
    ~Prover() { cudaFree(dev); }
    void upload() { CUDA_CHECK(cudaMemcpy(dev, &p, sizeof(p), cudaMemcpyHostToDevice)); }
    void prepare() {
        // Fixture construction is outside the proof timer, as is key generation.
        auto buf = arena.tmp(0, 6 * small);
        for (size_t i = 0; i < n; i += small) {
            cp(buf, eval[A].p + i, small * 32);
            cp(buf + small, eval[A].p + ((i + small) % n), 32);
            witness<<<grid(small), threads>>>(buf, buf + 2 * small, buf + 3 * small,
                                              buf + 4 * small, i, n - 1, tr.dom);
            for (int k = 1; k < 4; k++)
                cp(eval[k].p + i, buf + (k + 1) * small, small * 32);
            constants<<<grid(small), threads>>>(buf, buf + small, i, dev);
            cp(poly[L1].p + i, buf, small * 32);
            cp(poly[PI].p + i, buf + small, small * 32);
        }
        sync();
    }
    Point commit(Poly a, const std::function<void()> &launch = {}) {
        ++commitments;
        return msm.commit(a, srs, n, arena.tmp(msmOffset, msm.scratch()), streams.lane[1], launch);
    }
    void interpolate(int id) {
        tr.interpolate(eval[id], poly[id], arena.tmp(0, 2 * n), streams.lane[0]);
        CUDA_CHECK(cudaStreamSynchronize(streams.lane[0]));
    }
    void commitWithTransforms(int id, const char *label, const std::function<void()> &launch) {
        commits[id] = commit(poly[id], launch);
        if (label)
            transcript.append(label, commits[id]);
        CUDA_CHECK(cudaStreamSynchronize(streams.lane[0]));
    }
    void wires() {
        // Overlap independent iNTT and MSM on separate streams.
        interpolate(A);
        const char *names[] = {"w_l", "w_r", "w_o", "w_4"};
        for (int j = 0; j < 4; j++) {
            commitWithTransforms(j, names[j], [&] {
                tr.first(poly[j], expanded[j], arena.base, streams.lane[0], 0);
                if (j < 3)
                    tr.interpolate(eval[j + 1], poly[j + 1], arena.base, streams.lane[0]);
                // Neither linear nor aggregate is live until after the quotient.
                if (j < 2)
                    tr.first(poly[j], j == 0 ? linear : aggregate, arena.base, streams.lane[0], 7);
            });
        }
    }
    void lookup() {
        p.zeta = transcript.challenge("zeta");
        upload();
        auto buf = arena.tmp(0, 6 * small);
        put1(buf + 5 * small, p.zeta);
        for (size_t i = 0; i < n; i += small) {
            for (int j = 0; j < 4; j++)
                cp(buf + j * small, eval[j].p + i, 32 * small);
            cuda::compress_cuda_2(view(buf, 128 * small), view(buf + 4 * small, 32 * small),
                                  view(buf + 5 * small, 32), small * 4);
            cp(eval[FQ].p + i, buf + 4 * small, 32 * small);
        }
        sync();
        // Table = cyclic permutation of the public fixture tuples. Each
        // compressed query occurs once. combine_split therefore gives T,T.
        for (int id : {T, H1, H2}) {
            cp(eval[id].p, eval[FQ].p + 1, (n - 1) * 32);
            cp(eval[id].p + n - 1, eval[FQ].p, 32);
        }
        sync();
        // Queue independent interpolations ahead of each commitment.
        // FQ is ready first. T and H1 can be interpolated during its MSM.
        interpolate(FQ);
        auto s = streams.lane[0];
        commitWithTransforms(FQ, "f", [&] {
            for (int k : {T, H1})
                tr.interpolate(eval[k], poly[k], arena.base, s);
            for (int k : {T, FQ})
                tr.first(poly[k], expanded[k], arena.base, s, 0);
        });
        commitWithTransforms(H1, "h1", [&] {
            tr.interpolate(eval[H2], poly[H2], arena.base, s);
            tr.first(poly[H1], expanded[H1], arena.base, s, 0);
        });
        commitWithTransforms(H2, "h2", [&] { tr.first(poly[H2], expanded[H2], arena.base, s, 0); });
    }
    void grand(int id) {
        bool look = id == U;
        D *buf = arena.tmp(0, 7 * small + 1024), *r = buf + 4 * (small + 1), *scratch = r + small;
        D *carry = scratch + small, *last = carry + 1;
        put1(carry, p.one);
        for (size_t i = 0; i < n; i += small) {
            Pointers ptr{};
            for (int j = 0; j < 4; j++) {
                int k = look ? FQ + j : j;
                auto a = ptr.v[k] = buf + j * (small + 1);
                cp(a, eval[k].p + i, 32 * small);
                if (look)
                    cp(a + small, eval[k].p + ((i + small) % n), 32);
            }
            ratios<<<grid(small), threads>>>(r, ptr, i, tr.dom, dev, look);
            cp(last, r + small - 1, 32);
            // The artifact writes the exclusive scan back into its input.
            accumulate_mul_poly_(view(r, small * 32), view(scratch, small * 32));
            scale_scan<<<grid(small), threads>>>(r, carry);
            end_scan<<<1, 1>>>(carry, r, last, small);
            cp(eval[id].p + i, r, 32 * small);
        }
        require(load1(carry) == p.one, "grand product does not close");
        interpolate(id);
    }
    void permutation() {
        p.beta = transcript.challenge("beta");
        p.gamma = transcript.challenge("gamma");
        p.delta = transcript.challenge("delta");
        p.eps = transcript.challenge("epsilon");
        upload();
        grand(Z);
        commitWithTransforms(Z, "z", [&] {
            tr.first(poly[Z], expanded[Z], arena.base, streams.lane[0], 0);
            for (int id : {L1, PI})
                tr.first(poly[id], expanded[id], arena.base, streams.lane[0], 0);
        });
        grand(U);
        // All evaluation inputs are now dead. Start LDE-1 while committing U.
        commitWithTransforms(U, nullptr, [&] {
            tr.first(poly[U], expanded[U], arena.base, streams.lane[0], 0);
            // The last lookup evaluations have died. A quotient piece can
            // temporarily hold the corresponding coset input until recover.
            for (int j = 5; j < 8; j++)
                tr.first(poly[C], pieces[j], arena.base, streams.lane[0], j);
        });
        p.alpha = transcript.challenge("alpha");
        for (auto label : {"range", "logic", "fixed base", "variable base"})
            transcript.challenge(std::string(label) + " separation challenge");
        p.sep = transcript.challenge("lookup separation challenge");
        upload();
    }
    void quotient_round() {
        int K = tr.K, H = tr.H;
        int rows = qsize / K;
        // Lane 1 owns the MSM workspace exclusively until the join. The
        // submitting thread also owns the MSM host reduction and counter.
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        auto pending = std::async(std::launch::async, [this, device] {
            CUDA_CHECK(cudaSetDevice(device));
            for (size_t i = 0; i < earlyIds.size(); i++)
                early[i] = commit(poly[earlyIds[i]]);
        });
        // Lane 0 handles column NTT
        // and recovery, while lanes 0 and 2 alternate quotient tiles.
        for (int j = 0; j < 8; j++) {
            Poly source[NUM];
            for (int k = 0; k < NUM; k++) {
                source[k] = expanded[k];
                if (j == 0)
                    continue;
                if (j == 7 && (k == A || k == B)) {
                    source[k] = k == A ? linear : aggregate;
                    continue;
                }
                if (j >= 5 && k == C) {
                    source[k] = pieces[j];
                    continue;
                }
                tr.first(poly[k], expanded[k], arena.base, streams.lane[0], j);
            }
            // Wait for the transform workspace, never the independent MSM lane.
            CUDA_CHECK(cudaStreamSynchronize(streams.lane[0]));
            for (int r = 0; r < H; r += rows) {
                int lane = (r / rows) & 1;
                Stream s = streams.lane[2 * lane];
                auto tmp = arena.tmp(slot * lane, slot);
                size_t pitch = qsize + 1024;
                D *buf = tmp + NUM * pitch, *q = buf + pitch, *col = q + pitch;
                Pointers ptr{};
                for (int k = 0; k < NUM; k++) {
                    ptr.v[k] = tmp + k * pitch;
                    cp(buf, source[k].p + r * K, 32 * qsize, s);
                    cp(buf + qsize, source[k].p + ((r + rows) % H) * K, 32 * K, s);
                    tr.short_fft<false>(ptr.v[k], buf, rows + 1, r, s);
                }
                quotient<<<grid(qsize), threads, 0, s>>>(q, ptr, r, H, K, j, tr.dom, dev);
                tr.short_fft<true>(buf, q, rows, r, s);
                transpose_rows<<<grid(qsize), threads, 0, s>>>(col, buf, rows, K);
                CUDA_CHECK(cudaMemcpy2DAsync(temp.p + r, H * 32ull, col, rows * 32ull, rows * 32ull,
                                             K, cudaMemcpyDefault, s));
            }
            CUDA_CHECK(cudaStreamSynchronize(streams.lane[0]));
            CUDA_CHECK(cudaStreamSynchronize(streams.lane[2]));
            tr.recover(temp, pieces[j], arena.base, streams.lane[0], j);
        }
        pending.get();
        sync();
        for (size_t i = 0; i < n; i += small) {
            Pointers ptr{};
            for (int j = 0; j < 8; j++) {
                ptr.v[j] = arena.tmp(j * small, small);
                cp(ptr.v[j], pieces[j].p + i, 32 * small);
            }
            unmix<<<grid(small), threads>>>(ptr, dev, tr.dom);
            for (int j = 0; j < 8; j++)
                cp(pieces[j].p + i, ptr.v[j], 32 * small);
        }
        sync();
        for (int j = 0; j < 8; j++) {
            tc[j] = commit(pieces[j]);
            transcript.append("t_" + std::to_string(j + 1), tc[j]);
        }
    }
};
