# Model Porting Skill

## Goal
Move a model developed and validated on the NVIDIA reference stack to a target accelerator without silently changing model semantics.

## Procedure
1. Capture immutable source revision, model config, dependency lock, framework version, CUDA/NVIDIA reference versions and baseline request distribution.
2. Parse model config and source statically. Never execute uploaded model code in the API process.
3. Compare framework APIs, custom extensions, device APIs, dtype support, layouts, graph capture, collectives and attention/MoE kernels against the target adapter manifest.
4. Classify each issue as confirmed from evidence, likely risk, or unknown requiring runtime validation.
5. Prefer target-vendor native libraries for supported operators; then approved portable backends; then custom DSL/native kernels.
6. Create a minimal patch plan with files, symbols, dependency changes, test cases and rollback points.
7. Validate operator numerical parity, model-level parity and serving behavior separately.

## Acceptance
No claim of compatibility without target-device execution evidence. Preserve the NVIDIA baseline and record exact software/hardware fingerprints.
