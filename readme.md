**Table of Contents**

- [TL;DR](#tldr)
- [Remark](#remark)
- [Environment Requirements](#environment-requirements)
- [How to Run](#how-to-run)
  - [Evaluate NTT](#evaluate-ntt)
  - [Evaluate LDE](#evaluate-lde)
  - [Evaluate Missing Operators](#evaluate-missing-operators)
  - [Evaluate End-to-End](#evaluate-end-to-end)

### TL;DR
This artifact provides the minimal reproducible examples for *Pipelonk*’s segmentable operator library (sec.3 in the paper), including grand product, polynomial evaluation, polynomial division, number theoretic transforms (NTT), and low degree extension (LDE). It also includes a [CUDA end-to-end benchmark](e2e.cu) using the segment sizes from Table 2.
### Remark
- We have made every effort to ensure that the artifact's code correctly implements the logic and computational workload described in the paper. Nonetheless, it is provided as-is, without any guarantees, and should be independently validated before use in real systems.
- The **cpu baseline** results for the missing operators reported in the paper were obtained using the [*arkworks*’ Rust implementation](https://github.com/ZK-Garage/plonk). This artifact re-implements the same logic but uses the high-performance [_blst_](https://github.com/supranational/blst) library, written in assembly and C, resulting in baseline performance that is approximately 25%–55% faster than the data reported in the paper.
- The thread counts used for host-side permutation in NTT and LDE are tuned for our evaluation platform, so performance may vary on other systems.
### Environment Requirements
This artifact primarily targets x86_64 Linux systems equipped with NVIDIA Volta-class or newer GPUs. We have tested the code on NVIDIA H100 and RTX 4090 using CUDA 12.8 and Ubuntu 24.04. The required environment is listed below:
- CMake ≥ 3.18
- CUDA ≥ 12.0
- C++17 compiler (GCC ≥ 9 recommended)
- Linux OS(UBUNTU ≥20.04 recommended)
- The end-to-end benchmark additionally requires CMake ≥ 3.24, OpenMP, OpenSSL development headers and libraries, and `unzip` for input preparation.

### How to Run

The operator benchmarks below include the Pipelonk implementation and its baseline. The end-to-end benchmark runs the optimized prover.

#### Evaluate NTT
Build:

```
cd /path/to/ppopp26-artifact
cmake -S NTT -B NTT/build
cmake --build NTT/build -j
cd NTT/build
```

Evaluate Pipelonk NTT:

```
./NTT --bench-split 22
./NTT --bench-split 24
./NTT --bench-split 26
```

Evaluate the NTT baseline:

```
./NTT --bench-baseline 22
./NTT --bench-baseline 24
./NTT --bench-baseline 26
```

Optional correctness checks:

```
./NTT --check-split 22
./NTT --check-baseline 22
```

Optional sweep for tuning `ours_ntt` across `k=1..8`:

```
./NTT --bench-sweep <lg_N> [reps]
```

#### Evaluate LDE
Build:

```
cd /path/to/ppopp26-artifact
cmake -S LDE -B LDE/build
cmake --build LDE/build -j
cd LDE/build
```

Evaluate Pipelonk LDE for both `lambda=2` and `lambda=3`:

```
./LDE --bench 20
./LDE --bench 22
./LDE --bench 24
```

Evaluate the LDE baseline:

```
./LDE --bench-naive 20
./LDE --bench-naive 22
./LDE --bench-naive 24
```

To test only one expansion factor, pass `lambda` explicitly:

```
./LDE --bench <lg_N> <lambda>
./LDE --bench-naive <lg_N> <lambda>
```

Optional sweep for tuning `our_lde` across `k=1..8`:

```
./LDE --bench-sweep <lg_N> <lambda> [reps]
```
#### Evaluate Missing Operators
This test includes the grand product, polynomial evaluation, and polynomial division.
```
1. cd to the artifact directory
2. cd miss_ops
3. mkdir build & cd build
4. cmake ..
5. make -j
6. ./miss_ops
7. to test with input scale 2^{24}, change ```lg_N``` in line 90 to     24 and ```file_path``` in line 96 to ""../../input-24.bin""
```

#### Evaluate End-to-End

Run the following commands from the repository root. The 2²⁶ input consists of four consecutive copies of the 2²⁴ input. Skip that step for smaller runs.

```bash
cd /path/to/ppopp26-artifact
unzip -n input.bin.zip input.bin
unzip -n input-24.bin.zip input-24.bin
if [ ! -e input-26.bin ]; then
    cat input-24.bin input-24.bin input-24.bin input-24.bin > input-26.bin
fi

cmake -S E2E -B E2E/build
cmake --build E2E/build -j8

# Quick check with one proof
./E2E/build/E2E --bench 20 8 1
```

Use `./E2E/build/E2E --bench <logN> <GiB|all> [reps]`. The default is three repetitions. Use `all` to run every budget for one input size.

| logN | Input | Supported GPU budgets (GiB) |
|---|---|---|
| 20 | `input.bin` (first 2²⁰ elements) | 8, 16, 24 |
| 22 | `input.bin` | 8, 16, 24, 48 |
| 24 | `input-24.bin` | 8, 16, 24, 48, 80 |
| 26 | `input-26.bin` | 8, 16, 24, 48, 80 |

To reproduce the low-memory measurements on one GPU, run each configuration separately.

```bash
./E2E/build/E2E --bench 24 8 3
./E2E/build/E2E --bench 26 8 3
./E2E/build/E2E --bench 24 16 1
./E2E/build/E2E --bench 26 16 1
```
