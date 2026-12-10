# Kernel Engineering Skill

## Goal
Develop high-performance kernels for a named accelerator and workload distribution.

## Procedure
1. Recover exact operator semantics, shapes, strides, dtypes, layouts, broadcasting, masking and numerical tolerance.
2. Search target vendor libraries and validated kernel registry before generating code.
3. Build a shape/dtype/layout test matrix and reference implementation.
4. Generate candidate implementations using the target-native language or a validated multi-backend DSL.
5. Compile in an isolated, version-pinned worker; capture compiler diagnostics and binary provenance.
6. Run correctness tests before profiling. Reject candidates outside numerical tolerance.
7. Profile with vendor tooling; correlate launch overhead, occupancy, memory traffic, bandwidth, compute utilization and synchronization.
8. Optimize one bottleneck hypothesis at a time and retain all candidate results.

## Safety
Never run generated kernels on shared production devices without resource isolation, quotas and approval. Never infer measured latency from static code analysis.
