#!/usr/bin/env python3
"""Extract one frame from a shot video and create a Realizer reference asset."""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def project_id_from_path(path: str) -> str:
    value = Path(path).expanduser().resolve()
    return value.parent.name if value.name == "project.json" else value.name


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract a frame from a shot attempt and add it as a reference asset."
    )
    parser.add_argument("--project-id")
    parser.add_argument("--project-path", help="project.json path; derives project id")
    parser.add_argument("--shot-id", required=True)
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--asset-id")
    parser.add_argument("--prompt", default="")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("REALIZER_API_URL", "http://127.0.0.1:8010"),
    )
    args = parser.parse_args()
    project_id = args.project_id or (
        project_id_from_path(args.project_path) if args.project_path else None
    )
    if not project_id:
        parser.error("--project-id or --project-path is required")
    payload = {
        "attempt": args.attempt,
        "time": args.time,
        "asset_id": args.asset_id,
        "prompt": args.prompt,
    }
    url = (
        f"{args.api_url.rstrip('/')}/api/projects/{project_id}/shots/"
        f"{args.shot_id}/extract-frame"
    )
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {detail}", file=os.sys.stderr)
        return 1
    except Exception as exc:
        print(f"request failed: {exc}", file=os.sys.stderr)
        return 1
    asset = result.get("asset", {})
    print(json.dumps(asset, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
