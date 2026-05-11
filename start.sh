#!/bin/bash
# 容器内启动脚本：先确保 schema 就绪，然后启动 API。
# 知识库构建需手动调用：python scripts/build_kb.py --kb all
set -euo pipefail

cd "$(dirname "$0")"

if [ -f .env ]; then
    set -a; source .env; set +a
fi

PORT="${PORT:-8770}"

exec uvicorn src.main:app --host 0.0.0.0 --port "$PORT" --proxy-headers
