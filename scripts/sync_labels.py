"""Sync repository labels from .github/labels.yml using the GitHub REST API.

Usage:
    GITHUB_TOKEN=... GITHUB_REPOSITORY=owner/repo python scripts/sync_labels.py

Only needs a token with "Issues: read/write" (fine-grained) or `repo` (classic).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

LABELS_PATH = Path(__file__).resolve().parents[1] / ".github" / "labels.yml"


def _request(method: str, url: str, token: str, payload: dict | None = None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "sync-labels-script",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode()) if resp.status != 204 else None


def parse_labels(path: Path) -> list[dict]:
    """Parse the small, flat YAML list used by .github/labels.yml."""
    labels: dict[str, dict] = {}
    current: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if line.startswith("- name:"):
            current = line.split(":", 1)[1].strip()
            labels[current] = {}
        elif current and ":" in line:
            key, value = line.strip().split(":", 1)
            labels[current][key.strip()] = value.strip()
    return [{"name": name, **fields} for name, fields in labels.items()]


def main() -> None:
    token = os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not token or not repo:
        raise SystemExit("set GITHUB_TOKEN and GITHUB_REPOSITORY (owner/repo)")
    base = f"https://api.github.com/repos/{repo}/labels"
    for label in parse_labels(LABELS_PATH):
        name = label["name"]
        payload = {
            "name": name,
            "color": label.get("color", "ededed").lstrip("#"),
            "description": label.get("description", ""),
        }
        try:
            _request("PATCH", f"{base}/{urllib.parse.quote(name)}", token, payload)
            action = "updated"
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            _request("POST", base, token, payload)
            action = "created"
        print(f"{action}: {name}")


if __name__ == "__main__":
    main()
