# HeteroForge DSH Web Brand Plugin

A deployment-owned Web UI experience layer for HeteroForge. It uses public DSH Web client/host extension points and does not patch or copy files into the DSH Runtime installation.

## What it customizes

- Sidebar brand mark and wordmark (`sidebar.brand.mark`, `sidebar.brand.name`).
- Blank-conversation brand mark and localized headline/feature badge (`conversation.hero.brand.mark`).
- Light/dark brand accent tokens through the public `ctx.theme.overrideTokens()` API.
- Browser tab title and favicon, restored when the plugin is disposed.
- The Host plugin injects the `systemPrompt` service and registers a dedicated `heteroforge:product-identity` section at order `20000`. This is a model-facing prompt contribution, separate from the visual client plugin and from the global deployment persona suffix.

## Profile Bundle lifecycle

This package is installed as a first-class DSH Web Profile Bundle, not as a dependency of the DSH Runtime root package. The same bundle owns both the Host-side system-prompt contribution and the browser-side brand client:

```bash
dsh plugin --profile web add /path/to/managed/hforge-dsh-web-brand
```

The DSH CLI registers the package in `$DSH_HOME/profiles/web/package.json` under `dsh.profile.bundles`. The profile loader then applies this package's `dsh.bundle.patch` and inserts the Web client plugin. The HeteroForge MCP overlay does not insert the branding plugin a second time.

## Upgrade model

The HeteroForge installer copies this package to its managed plugin directory. `hforge doctor` and `hforge web` compare the profile registration, package metadata/version and every owned asset against that managed source. If the bundle is missing or stale, HeteroForge uses the DSH-supported `plugin remove` / `plugin add` commands to repair it before reporting Web readiness or launching the Web UI.

No vendor source file, generated asset or DSH Runtime `node_modules` file is modified. `hforge doctor` and `hforge web` fail closed when the installed bundle lacks the Host-side identity injector. If an upstream DSH release changes a public extension contract, final Web profile composition validation fails closed rather than silently running with partial branding.
