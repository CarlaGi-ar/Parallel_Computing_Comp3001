# CUDA Programming – Session 3

## Overview

This laboratory explores advanced GPU optimisation techniques to improve computational throughput, memory efficiency and data reuse in CUDA applications.

## Topics covered

- Global memory coalescing
- Shared memory utilisation
- Shared memory bank conflicts
- Shared memory padding
- Thread synchronisation
- GPU occupancy
- Efficient grid and block configurations
- Minimising host-device data transfers
- Loop unrolling
- Loop tiling
- Register blocking
- Software pipelining
- Memory latency hiding

## Practical exercises

- Basic CUDA matrix transposition
- Matrix transposition with multiple elements per thread
- Matrix transposition using shared memory
- Shared memory bank conflict reduction
- Matrix-matrix multiplication using global memory
- Tiled matrix-matrix multiplication using shared memory
- Matrix-matrix multiplication with register blocking
- Software pipelining for advanced GPU optimisation

## Learning objectives

- Develop efficient CUDA kernels.
- Improve global memory access patterns.
- Reduce redundant memory operations.
- Increase data reuse through shared memory and registers.
- Understand occupancy and hardware resource limitations.
- Compare basic and optimised GPU implementations.
- Understand the trade-offs between memory consumption, parallelism and computational performance.

## Technologies

CUDA C/C++, NVIDIA CUDA Toolkit, NVCC and Visual Studio.

## Acknowledgements

Based on COMP3001 laboratory materials provided by Dr Vasilios Kelefouras, University of Plymouth.
