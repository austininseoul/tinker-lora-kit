#!/usr/bin/env python3
"""Step 4: Download portable external_weights (adapter_model.safetensors + adapter_config.json) from Tinker."""
from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

from tinker_lora_kit.env_util import load_env

load_env()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export portable LoRA safetensors weights from Tinker.")
    ap.add_argument("--tinker-path", required=True, help="tinker://<id>:train:1/external_weights/<name>")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    os.environ.pop("TINKER_BASE_URL", None)
    import tinker

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rc = tinker.RestClient()
    resp = rc.get_external_weights_urls(args.tinker_path).result()
    files = getattr(resp, "files", None) or getattr(resp, "urls", None) or resp.model_dump()
    if isinstance(files, dict) and "files" in files:
        files = files["files"]

    if isinstance(files, dict):
        items = [(k, v) for k, v in files.items() if isinstance(v, str) and v.startswith("http")]
    elif isinstance(files, list):
        items = [(x.get("filename") or x.get("name") or x.get("path"), x.get("url")) for x in files if x.get("url")]
    else:
        raise RuntimeError(f"Unexpected external weights response format: {type(files)}")

    for name, url in items:
        dest = out_dir / Path(name).name
        print(f"Downloading {dest.name}...", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f"Saved {dest} ({dest.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
