# Third-party notices

## DeepSeek Harness CLI and Web runtime

HeteroForge v1.0.2 installs the following upstream npm packages into a private runtime prefix:

- `@deepseek-ai/dsh@0.2.3-alpha.4` — official DeepSeek Harness CLI/runtime and shipped Web profile.
- `pnpm@11.28.5` — package manager distributed with the private DSH runtime for profile/package operations.

## DeepSeek Harness TUI

- `@gblelis/dsh-tui@0.2.2` — third-party TUI front end for DSH. The installer initializes its embedded bundle into `$DSH_HOME/profiles/tui` and always passes the official DSH alpha.4 `lib/bin.js` using `--dsh-bin`. The package's transitive DSH dependency is overridden to alpha.4. Its compatibility range and license remain those published by the upstream package.

These are installed as third-party dependencies, not vendored source. Their licenses, notices, and source provenance remain authoritative. DSH alpha.4 is a pre-release; pinning is intentional and upgrades must be explicit.

## DeepSeek Harness Python SDK

The Agent Worker currently uses the separately published official Python SDK/runtime wheel `deepseek-harness-sdk==0.2.3a3`. This Python distribution is not the Node CLI alpha.4 package. At the v1.0.2 release cut, no official Python SDK/runtime wheel matching `0.2.3-alpha.4` was published; see `docs-dsh-dual-ui-v1.0.2.md` for the version boundary.

## HeteroForge MCP bridge

`cli/hforge/mcp_proxy.py` is HeteroForge-owned integration code. It implements the MCP JSON-RPC stdio boundary and forwards allow-listed capability requests to the protected HeteroForge API.
