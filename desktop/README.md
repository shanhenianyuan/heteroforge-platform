# HeteroForge Desktop (Tauri 2)

## Development

From the repository root:

```bash
npm install --prefix frontend
npm install --prefix desktop
npm --prefix desktop run dev
```

The desktop dev script renders a development-only updater configuration. It does not contain a release signing key.

## Create the updater signing key once

```bash
npm --prefix desktop run tauri -- signer generate -- -w ~/.tauri/heteroforge.key
```

Keep `~/.tauri/heteroforge.key` private and backed up offline. The `.pub` content becomes the CI secret `TAURI_UPDATER_PUBLIC_KEY`; the private key content becomes the CI secret `TAURI_SIGNING_PRIVATE_KEY`, with `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` if a password was set. Do not commit either key.

## Signed release

Publish a GitHub Release matching the app SemVer (for example `v0.8.0`). Configure the three GitHub Actions secrets above. The release workflow renders the Tauri configuration with an HTTPS endpoint, then `tauri-apps/tauri-action@v1` builds platform installers and uploads signed updater artifacts plus `latest.json` to the release.

For a local manual signed build, set the same environment variables and run:

```bash
python desktop/scripts/render_tauri_config.py
npm --prefix desktop run build
```

The updater verifies signed bundles; do not enable `dangerousInsecureTransportProtocol`. Windows/macOS code-signing certificates are a separate distribution trust requirement and are not supplied by the updater signing key alone.
