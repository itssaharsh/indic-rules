#!/bin/bash
# version_or_path.sh <rows.jsonl> <adapter folder> <out folder>: the arms of version_or_path.py, one clean environment each,
# packages as published up to 9 Dec 2026 (the first two logs were made on 8 Dec). Absolute paths.
cd "$(dirname "$0")"; ROWS=$1 ADAPTER=$2 OUT=$3; mkdir -p "$OUT"
run() {  # arm, transformers version, precision, extra uv arguments
  local arm=$1 v=$2 dt=$3; shift 3
  uv run -q --no-project --python 3.12 --exclude-newer 2026-12-09T11:30:00Z --with torch --with torchvision --with pillow --with accelerate --with peft --with "transformers==$v" "$@" \
    python version_or_path.py "$arm" "$v" "$dt" "$ROWS" "$ADAPTER" "$OUT" || echo "ARM FAILED $arm"
}
run 1-5.13.0-as-first-logged 5.13.0 bfloat16
run 2-5.27.0-as-first-logged 5.27.0 bfloat16
USE_HUB_KERNELS=0 run 3-5.27.0-plain-pytorch 5.27.0 bfloat16
run 4-5.13.0-fast-code 5.13.0 bfloat16 --with flash-linear-attention
run 5-5.16.1-plain-pytorch 5.16.1 bfloat16
run 6-5.17.0-plain-pytorch 5.17.0 bfloat16
run 7-5.13.0-full-precision 5.13.0 float32
USE_HUB_KERNELS=0 run 8-5.27.0-full-precision 5.27.0 float32
uv run -q --no-project --python 3.12 --with torch --with numpy python version_or_path_table.py "$OUT"
