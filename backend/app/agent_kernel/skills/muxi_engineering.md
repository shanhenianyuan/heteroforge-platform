# MetaX / 沐曦 Engineering Skill

## Mandatory version pinning
Capture exact GPU SKU (MXC500/MXC600 family and concrete card), firmware, driver, MXMACA SDK, `mxcc`, Runtime/ACL, mcPyTorch, mcTriton, mcApex, math libraries and MCCL versions. The developer portal contains versioned release notes and programming/API/performance documents; a portal entry is not proof that the selected package is installed or supports the target SKU.

## Layer responsibilities
- MXMACA compiler (e.g. `mxcc`): compile supported C/C++ device source to device code; confirm flags, target architecture and emitted artifact for the installed release.
- MXMACA Runtime: device discovery, context/device selection, stream/event, memory allocation/copy, execution and synchronization APIs.
- ACL / native libraries: reuse documented AI & compute library paths before writing custom kernels.
- mcPyTorch: verify PyTorch/operator/extension compatibility and framework semantics.
- mcTriton: validate its exact fork/version and language-feature/backend coverage; do not assume upstream Triton feature parity.
- mcApex: inspect supported fused operators and package versions before replacing them.
- MCCL: independently validate multi-GPU communication correctness and topology behavior.

## Profiling sequence
- mcTracer: runtime/API and kernel activity timeline to locate launches, waits, copies and runtime overhead.
- mcProfiler: deeper kernel metrics, SOL/Roofline and memory/compute/scheduling views where supported by the installed software and device.
- Keep profiler version, capture scope, target machine and sampling overhead in the evidence record.

## Porting strategy
1. Map CUDA Runtime calls to MXMACA Runtime semantic equivalents, not just names.
2. Map library operators and framework extensions to validated mcApex/ACL/mcPyTorch implementations.
3. Validate mcTriton feature coverage for each operator and shape/dtype.
4. Only then design MXMACA-native kernel fallback.
5. Compile in a version-pinned worker, test edge cases and multi-seed parity, then profile.

## Do not assume
- Universal binary/API compatibility with CUDA.
- Identical compiler behavior or performance across MXC SKUs and MXMACA releases.
- A profiler metric name has identical semantics to an NVIDIA metric.
- A release note's performance improvement applies to unlisted model shapes or package versions.
