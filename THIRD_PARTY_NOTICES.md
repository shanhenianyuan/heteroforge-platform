# Third-party notices

## Managed Agent Web runtime

HeteroForge installs the following upstream packages into a private runtime prefix:

- `@deepseek-ai/dsh@0.2.3-alpha.4` — official Agent runtime and shipped Web profile, managed as an implementation dependency behind the HeteroForge portal.
- `pnpm@11.28.5` — package manager distributed with the private runtime for profile/package operations.

HeteroForge does not modify upstream source files, compiled artifacts or the upstream package's `node_modules` contents. The HeteroForge Web brand is installed as a separate external Web Profile Bundle.

## HeteroForge Native Shell

The terminal interface at `cli/hforge/tui.mjs` is first-party HeteroForge code. It uses Node.js built-in modules and the HeteroForge Agent Server API; no third-party DSH TUI package is installed or launched by the current release.

## DeepSeek Harness Python SDK

The Agent Worker currently uses the separately published official Python SDK/runtime wheel `deepseek-harness-sdk==0.2.3a3`. This Python distribution is not the Node CLI alpha.4 package. The Python SDK and Node Web runtime are separately versioned distribution artifacts.

## HeteroForge MCP bridge

`cli/hforge/mcp_proxy.py` is HeteroForge-owned integration code. It implements the MCP JSON-RPC stdio boundary and forwards allow-listed capability requests to the protected HeteroForge API.

## Treecode Attention research reference

The first-party bounded CPU reference is an independent numerical implementation
of the mathematical ideas in Bramas and Flint, arXiv:2612.18616v1
(https://arxiv.org/html/2612.18616v1). No upstream repository source, weights or
GPU kernels are copied or vendored. Upstream code access and license were not
verified; the link in the paper is provenance, not a software dependency.
NumPy 2.2.6 is a separately installed dependency under its upstream terms.
