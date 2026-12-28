<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&amp;color=0%3A0F2027%2C100%3A76B900&amp;height=200&amp;section=header&amp;fontColor=ffffff&amp;animation=fadeIn&amp;text=CUDA%20Neural%20Network&amp;fontSize=42&amp;fontAlignY=36&amp;desc=48%20s%20%E2%86%92%200.19%20s%20%C2%B7%20four%20rewrites%20of%20one%20network&amp;descSize=17&amp;descAlignY=58" alt="CUDA Neural Network"/>

<img src="https://img.shields.io/badge/Speed--up-~255x-2ea44f?style=for-the-badge" alt="Speed-up: ~255x"/> <img src="https://img.shields.io/badge/Training-0.188%20s-1f6feb?style=for-the-badge" alt="Training: 0.188 s"/> <img src="https://img.shields.io/badge/Versions-4-8957e5?style=for-the-badge" alt="Versions: 4"/>

<img src="https://img.shields.io/badge/CUDA-76B900?style=flat-square&amp;logo=nvidia&amp;logoColor=white" alt="CUDA"/> <img src="https://img.shields.io/badge/cuBLAS-76B900?style=flat-square&amp;logo=nvidia&amp;logoColor=white" alt="cuBLAS"/> <img src="https://img.shields.io/badge/C-A8B9CC?style=flat-square&amp;logo=c&amp;logoColor=white" alt="C"/>

</div>

---
A fully connected neural network for MNIST (784 → 128 ReLU → 10 softmax), written from
scratch four times. Each version removes the previous version's bottleneck: from plain C
on the CPU, to hand-written CUDA kernels, to cuBLAS on tensor cores.

**Result: 3-epoch training went from 48.0 s to 0.188 s, about 255× faster end to end.**

Built for *High Performance Computing (CS4110)* at FAST-NUCES, by Muhammad Hasan Waqar,
Muhammad Mahad Khan and Muhammad Owais.

## 📊 Results

| Version | What changed | Training time (3 epochs) | Speedup vs previous | Test accuracy |
|---|---|---|---|---|
| **V1** CPU (C) | Sequential baseline | 48.023 s | – | 96.75% |
| **V2** Naive CUDA | Fused forward/backward kernels, one sample at a time | 18.789 s | 2.6× | 95.64% |
| **V3** Optimized CUDA | Batches of 128, shared-memory tiled matmul, coalesced access, fewer syncs | 0.432 s | 43.5× | 95.01% |
| **V4** Tensor cores | cuBLAS SGEMM in TF32, float32, 4 CUDA streams, async copies, batches of 256 | 0.188 s | 2.3× | 93.11% |

## 💡 What each step taught us

- **V1 → V2:** moving to the GPU only gave 2.6×, because copying each sample to the GPU
  one at a time dominated the runtime.
- **V2 → V3:** batching was the real win at 43×. Fewer transfers, coalesced memory
  access, and caching tiles in shared memory.
- **V3 → V4:** tensor cores, single precision and streams gave another 2.3×. The trade-off
  was accuracy: TF32 precision and a higher learning rate (0.1) cost about 2 points.
- **What's left:** softmax still runs on the host in V4. Moving it to the device and
  overlapping streams better are the next steps.

## 🚀 Run it

Requires the CUDA toolkit; V4 also needs cuBLAS.

1. Download MNIST (`train-images.idx3-ubyte`, `train-labels.idx1-ubyte`,
   `t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`) into a `data/` folder next to
   the version you want to run.
2. `cd v4 && make`. Each `makefile` builds and runs that version, and `make profile`
   produces a gprof report.

The makefiles target `-arch=sm_60`. Change this to match your GPU.

---

<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&amp;color=0%3A0F2027%2C100%3A76B900&amp;height=110&amp;section=footer&amp;fontColor=ffffff&amp;animation=fadeIn" alt="footer"/>

</div>
