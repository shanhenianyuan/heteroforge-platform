#!/usr/bin/env python3
"""Render the Tauri config with release-only updater trust settings."""
from __future__ import annotations
import os
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "src-tauri" / "tauri.conf.template.json"
OUTPUT = ROOT / "src-tauri" / "tauri.conf.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    public_key = os.getenv("TAURI_UPDATER_PUBLIC_KEY", "").strip()
    endpoint = os.getenv("TAURI_UPDATER_ENDPOINT", "").strip()
    dev = args.dev or os.getenv("HETEROFORGE_DESKTOP_DEV_UNSIGNED", "false").lower() in {"1", "true", "yes"}
    if not dev:
        if not public_key or len(public_key) < 40:
            raise SystemExit("TAURI_UPDATER_PUBLIC_KEY is required for signed release builds")
        if not endpoint.startswith("https://"):
            raise SystemExit("TAURI_UPDATER_ENDPOINT must use HTTPS")
    else:
        public_key = public_key or "DEV_UNSIGNED_UPDATER_DISABLED"
        endpoint = endpoint or "https://updates.invalid/dev-only"
    text = TEMPLATE.read_text(encoding="utf-8")
    text = text.replace("__TAURI_UPDATER_PUBLIC_KEY__", public_key)
    text = text.replace("__TAURI_UPDATER_ENDPOINT__", endpoint)
    if "__TAURI_" in text:
        raise SystemExit("unresolved Tauri config placeholders")
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Rendered {OUTPUT}")


if __name__ == "__main__":
    main()
