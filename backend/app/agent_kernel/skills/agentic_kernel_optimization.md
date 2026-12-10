# Agentic Kernel Optimization Skill

## Core loop
Semantic contract → baseline → candidate generation/search → compile → correctness gate → profiler-guided diagnosis → candidate update → clean benchmark → Pareto selection → artifact provenance.

## Architecture
- Principal Orchestrator owns goals, budgets, DAG, cross-agent synthesis, approvals and final acceptance.
- Model/Operator Analyst owns semantics and representative shape distributions.
- Hardware Specialist owns target capability and exact SDK/architecture constraints.
- Kernel Engineer owns implementation candidates and compiler diagnostics.
- Profiler Analyst converts vendor metrics into bottleneck hypotheses and decides which deeper tools are warranted.
- Validation Agent owns numerical correctness and benchmark anti-cheating gates.
- Security Reviewer owns sandbox/resource boundaries, provenance and promotion permissions.

## Search discipline
- Search only candidates that pass static validation and compilation.
- Correctness is a hard gate before performance scoring.
- Maintain a candidate frontier with source/config hash, compile outcome, correctness status, profiler fingerprint and measurements.
- Use adaptive exploration (e.g. progressive widening or Bayesian/MCTS-inspired search) only when the evaluation budget and objective are explicit; prune invalid/dead-end candidates.
- Optimize one causal hypothesis at a time and retain negative results to avoid repeating failures.
- Select a Pareto set across latency, throughput, energy, memory and numerical error rather than maximizing one metric blindly.

## Anti-hacking and evidence
- Verify outputs against the reference implementation on unseen/randomized inputs.
- Prevent shape-specific hardcoding, skipped work, benchmark detection and precision relaxation.
- Run final benchmarks separately from profiler collection with fixed clock/thermal and workload policy where possible.
- Never let an agent promote its own candidate. Promotion requires independent validation and human approval.
