# HeteroForge 1.0.18 verification, 2026-12-18

Based on 1.0.17. Database schema stays at 1.0.17.

- Python 3.12 full regression passed with 431 tests including 35 new Runtime tests. Starlette and SQLite raised deprecation warnings.
- Vite production build passed. Local Chromium smoke check covered engine component catalogue, inference service navigation, graph import and matched unit display.
- CPU autoregressive replay completed two rounds. Eight joint trials yielded six signed measurements and five nondominated points in the packaged run. Two changed responses were rejected. TEC test identities exercised transfer and rollback.
- See docs-runtime-synthesis-v1.0.18.md for reproduction, assumptions, hardware integration and release boundaries. No accelerator, production traces, live vLLM/SGLang service, external LLM, production TEC or deployment verified.
