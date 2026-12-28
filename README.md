# From 48 s to 0.19 s: Accelerating a Neural Network with CUDA

A fully connected neural network for MNIST (784 → 128 ReLU → 10 softmax), written from
scratch four times. Each version removes the previous version's bottleneck: from plain C
on the CPU, to hand-written CUDA kernels, to cuBLAS on tensor cores.

**Result: 3-epoch training went from 48.0 s to 0.188 s, about 255× faster end to end.**

Built for *High Performance Computing (CS4110)* at FAST-NUCES, by Muhammad Hasan Waqar,
Muhammad Mahad Khan and Muhammad Owais.

## Results

| Version | What changed | Training time (3 epochs) | Speedup vs previous | Test accuracy |
|---|---|---|---|---|
| **V1** CPU (C) | Sequential baseline | 48.023 s | – | 96.75% |
| **V2** Naive CUDA | Fused forward/backward kernels, one sample at a time | 18.789 s | 2.6× | 95.64% |
| **V3** Optimized CUDA | Batches of 128, shared-memory tiled matmul, coalesced access, fewer syncs | 0.432 s | 43.5× | 95.01% |
| **V4** Tensor cores | cuBLAS SGEMM in TF32, float32, 4 CUDA streams, async copies, batches of 256 | 0.188 s | 2.3× | 93.11% |

## What each step taught us

- **V1 → V2:** moving to the GPU only gave 2.6×, because copying each sample to the GPU
  one at a time dominated the runtime.
- **V2 → V3:** batching was the real win at 43×. Fewer transfers, coalesced memory
  access, and caching tiles in shared memory.
- **V3 → V4:** tensor cores, single precision and streams gave another 2.3×. The trade-off
  was accuracy: TF32 precision and a higher learning rate (0.1) cost about 2 points.
- **What's left:** softmax still runs on the host in V4. Moving it to the device and
  overlapping streams better are the next steps.

## Run it

Requires the CUDA toolkit; V4 also needs cuBLAS.

1. Download MNIST (`train-images.idx3-ubyte`, `train-labels.idx1-ubyte`,
   `t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`) into a `data/` folder next to
   the version you want to run.
2. `cd v4 && make`. Each `makefile` builds and runs that version, and `make profile`
   produces a gprof report.

The makefiles target `-arch=sm_60`. Change this to match your GPU.
