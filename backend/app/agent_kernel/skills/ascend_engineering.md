# Huawei Ascend Engineering Skill

## Mandatory compatibility fingerprint
Record exact Ascend SKU, firmware, driver, CANN release, Python, PyTorch, `torch_npu`, MindSpore (if used), compiler, operator package and communication libraries. Use the official CANN version/product compatibility matrix for the exact environment.

## Layer responsibilities
- CANN: heterogeneous compute architecture between frameworks and Ascend processors; treat it as a versioned software stack, not one single compiler.
- `torch_npu`: PyTorch adaptation layer; validate framework/operator/device semantics and package matrix.
- Ascend C: native operator/kernel development with Ascend-specific execution, memory and synchronization model.
- CATLASS / PyPTO: use as documented operator-authoring paths only after checking support in the selected CANN release and hardware generation.
- ATC: offline model conversion/build path. Preserve conversion configuration and validate model-level numerical parity after conversion.
- AOE: automatic optimization path; retain before/after configs and evidence.
- HCCL: validate distributed collectives and topology separately from single-device correctness.
- AMCT: compression/quantization tools; quality gates and target kernel support are mandatory.

## Debug and profiling
Choose among msProf/performance tools, operator precision/debug tools, memory analysis tools and compiler diagnostics based on the question. Distinguish compile, operator correctness, model precision and end-to-end performance as separate gates.

## Experimental Agent-friendly DSL
The current public CANN 9.3.0-beta.1 documentation describes CANNBot-DSL for Ascend 950PR/950DT and labels the interface experimental. Enable this path only when the exact product and CANN release match. Never generalize it to all Ascend devices or stable production releases.

## Porting sequence
1. Inventory CUDA-specific code and operators.
2. Map supported operations to CANN/framework/native operator libraries.
3. Identify unsupported ops and choose Ascend C/CATLASS/PyPTO paths with version evidence.
4. Compile, run multi-shape numerical tests and compare model outputs.
5. Profile with release-matched tools and optimize one measured bottleneck at a time.

## Required outputs
Version matrix, operator coverage table, conversion/build logs, precision report, profiling artifacts, HCCL tests where applicable, and rollback evidence.
