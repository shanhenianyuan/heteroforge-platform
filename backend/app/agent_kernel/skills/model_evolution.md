# Model Evolution Skill

## Goal
Choose between quantization, pruning, architecture changes and teacher-student distillation under a quality and target-hardware constraint.

## Procedure
1. Define task-quality floors and workload/SLO targets before compression.
2. Check target runtime and native kernel support for the proposed precision and quantization scheme.
3. Establish an uncompressed baseline and representative calibration/evaluation sets.
4. Run quantization experiments first when they can meet quality floors; otherwise evaluate structured pruning or student design.
5. For distillation, define teacher targets, student architecture, data provenance, loss terms, checkpoint cadence and early-stop rules.
6. Evaluate quality, memory, latency, throughput and energy on the actual target device.

## Acceptance
No compressed or distilled model is promoted based on size alone. Preserve teacher/baseline references and report quality regressions by task slice.
