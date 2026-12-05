#!/usr/bin/env bash
# Build a shared local base image with ripgrep + Node 24 + @deepseek-ai/dsh baked in,
# and optionally rewrite datasets/nl2repo/*/environment/Dockerfile to use it.
# Cuts per-trial Harbor build + DSHAgent.setup() from ~3 min to ~2 sec.
#
# Usage:
#   bash scripts/build_nl2repo_dsh_base.sh            # build base image only
#   bash scripts/build_nl2repo_dsh_base.sh --apply    # build + rewrite datasets/nl2repo/*/environment/Dockerfile
set -euo pipefail
cd "$(dirname "$0")/.."

DSH_VERSION="${DSH_VERSION:-0.2.0-rc.2}"
IMAGE="localhost/nl2repo-dsh-base:${DSH_VERSION}"
DATASET="${DATASET:-datasets/nl2repo}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

cat > "$TMP_DIR/Dockerfile" <<EOF
FROM python:3.12-bookworm
RUN apt-get update \\
 && apt-get install -y --no-install-recommends ripgrep curl ca-certificates xz-utils \\
 && rm -rf /var/lib/apt/lists/*
RUN ARCH=\$(dpkg --print-architecture) \\
 && NODE_ARCH=\$([ "\$ARCH" = "arm64" ] && echo arm64 || echo x64) \\
 && NODE_VER=\$(curl -fsSL https://nodejs.org/dist/index.json | python3 -c "import sys,json; print(next(x['version'] for x in json.load(sys.stdin) if x['version'].startswith('v24.')))") \\
 && curl -fsSL "https://nodejs.org/dist/\${NODE_VER}/node-\${NODE_VER}-linux-\${NODE_ARCH}.tar.xz" | tar --no-same-owner -xJ -C /usr/local --strip-components=1 \\
 && node --version && npm --version
RUN mkdir -p /opt/agentcard-dsh \\
 && npm install --prefix /opt/agentcard-dsh --no-audit --no-fund --loglevel=error @deepseek-ai/dsh@${DSH_VERSION} \\
 && /opt/agentcard-dsh/node_modules/.bin/dsh --version
WORKDIR /workspace
EOF

docker build -t "$IMAGE" "$TMP_DIR"

if [ "${1:-}" = "--apply" ]; then
    python3 - "$DATASET" "$IMAGE" <<'PY'
import glob, os, sys
dataset, image = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(dataset, "*", "environment", "Dockerfile")))
old = """FROM python:3.12-bookworm

RUN apt-get update \\
 && apt-get install -y --no-install-recommends ripgrep \\
 && rm -rf /var/lib/apt/lists/*"""
updated = 0
for p in files:
    txt = open(p, encoding="utf-8").read()
    if old in txt:
        open(p, "w", encoding="utf-8").write(txt.replace(old, f"FROM {image}", 1))
        updated += 1
print(f"Updated {updated} / {len(files)} Dockerfiles to FROM {image}")
PY
fi
