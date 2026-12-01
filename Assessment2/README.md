# Assessment 2 – Performance Evaluation and Optimisation of a Convolutional Neural Network

**Module:** COMP3001 – Parallel Computing  
**University:** University of Plymouth  
**Academic year:** 2026/2027  
**Assessment weighting:** 70%  
**Status:** In progress

## Overview

This project continues the performance optimisation of a Convolutional Neural Network (CNN) developed during Assessment 1, extending the investigation to CPU multithreading, SIMD vectorisation, GPU computing and high-performance computing architectures.

The project focuses on developing, evaluating and comparing efficient CPU and GPU implementations while maintaining computational correctness.

## Task A – OpenMP Optimisation (20 marks)

Implementation and evaluation of two OpenMP parallelisation strategies using a batch size of B = 4.

### A1 – Loop-based parallelism

- OpenMP loop parallelisation
- CPU multithreading
- OpenMP SIMD vectorisation
- Shared and private variables
- Reduction operations
- Memory alignment
- CNN latency measurement

### A2 – Task-based parallelism

- OpenMP sections
- Independent processing of four batches
- OpenMP SIMD vectorisation
- Performance comparison with loop-based parallelism

Both implementations use OpenMP exclusively.

## Task B – CUDA Optimisation (30 marks)

Development of optimised CUDA kernels for selected CNN layers.

### B1 – Conv2D + ReLU

- GPU-based convolution
- Kernel fusion
- Shared memory optimisation
- Efficient thread and block configurations
- Memory access optimisation

### B2 – Fully Connected + ReLU

- GPU-based fully connected computation
- Kernel fusion
- Shared memory utilisation
- Data reuse and parallel computation

The remaining CNN layers are executed on the CPU.

## Task C – CPU Optimisation (25 marks)

Optimisation of the Conv2D + ReLU routine using advanced CPU optimisation techniques.

Techniques to investigate include:

- AVX and FMA intrinsics
- SIMD vectorisation
- Register blocking
- OpenMP multithreading
- Loop tiling
- Array copying
- Kernel fusion
- Cache and memory optimisation

## Task D – Performance Evaluation on Lovelace (10 marks)

Experimental evaluation of the CPU and GPU Conv2D + ReLU implementations on the Lovelace supercomputer.

- Performance measurement using FLOP/s and GFLOP/s
- Batch size B = 1
- Batch size B = 40
- Individual convolution layer benchmarking
- CPU and GPU data transfer overhead
- Comparative performance graphs

## Task E – Performance Analysis (15 marks)

Critical analysis of the experimental results obtained from Task D.

- CPU versus GPU performance
- Impact of CNN layer dimensions
- Influence of batch size
- Memory hierarchy and cache utilisation
- Host-device data transfer overhead
- Computational efficiency
- Architectural limitations and performance bottlenecks

## Development environments

- Windows – Visual Studio
- Ubuntu Linux – GCC
- NVIDIA CUDA Toolkit – NVCC
- Lovelace supercomputer

## Performance metrics

- Execution time (seconds)
- CNN latency
- Speedup
- FLOP/s
- GFLOP/s
- Scalability
- CPU and GPU transfer overhead

## Project files

| File | Description |
|---|---|
| TaskA.c | OpenMP implementations |
| TaskB.cu | CUDA implementations |
| TaskC.c | Advanced CPU optimisation |
| TaskDE.pdf | Performance evaluation and analysis |
| Lovelace | Supercomputer source files, scripts and experimental results |

## Results

Performance measurements, experimental findings and comparative graphs will be added as the project progresses.

## Acknowledgements

Based on COMP3001 assessment and laboratory materials provided by Dr Vasilios Kelefouras, University of Plymouth.
