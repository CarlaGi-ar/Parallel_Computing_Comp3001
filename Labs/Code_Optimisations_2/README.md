# Compiler Options and Code Optimisations 2

## Overview

This laboratory investigates advanced optimisation techniques for memory-bound and compute-bound algorithms, focusing on data reuse, cache efficiency and computational throughput.

## Topics covered

- Roofline performance model
- Arithmetic intensity
- Theoretical peak FLOP/s
- Memory-bound versus compute-bound kernels
- Matrix-vector multiplication
- Matrix-matrix multiplication
- Register blocking
- Loop tiling
- Loop merging
- Array copying and matrix transposition
- Advanced SIMD vectorisation
- Software prefetching (optional)

## Learning objectives

- Identify architectural performance bottlenecks.
- Evaluate performance using GFLOP/s.
- Reduce load and store instructions.
- Improve data locality and register reuse.
- Compare different register blocking factors and tile sizes.
- Combine vectorisation with advanced optimisation techniques.

## Technologies

C/C++, GCC, SSE, AVX, FMA, Valgrind and Ubuntu Linux.

## Acknowledgements

Based on COMP3001 laboratory materials provided by Dr Vasilios Kelefouras, University of Plymouth.
