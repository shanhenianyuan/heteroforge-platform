# NVIDIA Engineering Skill

## Role
Use NVIDIA as the reproducible reference implementation and as a target backend when selected. A CUDA pass is not evidence that a different accelerator is compatible.

## Evidence and environment
- Freeze GPU model/architecture, driver, CUDA toolkit, compiler, PyTorch, extension ABI, cuBLAS/cuDNN/NCCL, Triton and inference engine versions.
- Preserve source revision, build flags, model config, input corpus, RNG seeds, warm-up and benchmark protocol.
- Check architecture and release-specific availability before using Tensor Core, asynchronous copy, TMA, WGMMA, FP8/FP4 or CuTe DSL paths.

## Profiling sequence
1. Use Nsight Systems to inspect CUDA API calls, kernel timeline, memcpy, streams, synchronization and host gaps.
2. Narrow to candidate kernels and use Nsight Compute for launch, compute pipeline, memory, occupancy and instruction evidence.
3. Use roofline and resource metrics to generate one falsifiable bottleneck hypothesis at a time.
4. Account for counter collection/replay overhead; use separate clean runs for final timing.

## Kernel strategy
- Reuse cuBLAS/cuDNN or validated CUTLASS/CuTe components where appropriate.
- Triton/CuTe/CUDA custom kernels require shape/dtype/layout coverage, multi-seed numerical tests and artifact provenance.
- Keep optimized library and original framework path as fallback.

## Inference strategy
Evaluate a serving engine against the actual prompt/output distribution, concurrency and SLO; include KV cache, batching, prefix caching, TP/PP and quantization. Do not optimize only peak tokens/s.

## Required outputs
Environment fingerprint, profiler evidence, semantic contract, correctness report, clean benchmark report, source/binary hashes and rollback path.
