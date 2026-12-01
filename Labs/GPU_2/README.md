# CUDA Programming – Session 2

## Overview

This laboratory investigates the CUDA execution model, GPU memory hierarchy and multidimensional thread indexing. It explores different approaches to distributing computational workloads across GPU resources.

## Topics covered

- Streaming Multiprocessors (SMs)
- CUDA cores and warps
- Warp scheduling
- Memory latency hiding
- GPU memory hierarchy
- Global, local, shared and constant memory
- Registers and cache memory
- One-dimensional and multidimensional thread indexing
- Grid and block configurations
- Dynamic and static device memory allocation
- Pinned host memory
- Grid-stride loops
- NVIDIA Nsight profiling

## Practical exercises

- Vector addition using multiple blocks
- Vector addition using multiple threads
- One-dimensional grids and blocks
- Two-dimensional grids
- Static GPU memory allocation
- Pinned host memory allocation
- Parallel matrix addition
- Grid-stride loop implementations

## Learning objectives

- Understand how GPU hardware executes CUDA kernels.
- Map computational problems onto different thread configurations.
- Calculate global thread indices.
- Understand GPU memory types and their performance characteristics.
- Develop scalable CUDA implementations for different input sizes.
- Investigate GPU performance using profiling tools.

## Technologies

CUDA C/C++, NVIDIA CUDA Toolkit, NVCC, NVIDIA Nsight and Visual Studio.

## Acknowledgements

Based on COMP3001 laboratory materials provided by Dr Vasilios Kelefouras, University of Plymouth.
