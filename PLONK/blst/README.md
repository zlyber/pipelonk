# blst

Pipelonk uses [blst](https://github.com/supranational/blst) for BLS12-381 arithmetic on the CPU. The operator benchmarks link the assembly routines through [CMake](CMakeLists.txt). The [end-to-end benchmark](../../E2E/CMakeLists.txt) also compiles `src/server.c` for group operations and pairing checks.
