#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${TMPDIR:-/tmp}/nvdriver-video-codecs-test.d
mkdir -p "$OUT"
INC=(
  -I"$ROOT/src/kernel-darwin/nvgeforce/include"
  -I"$ROOT/src/kernel-darwin/nvrm-os/include"
  -I"$ROOT/mesa/src/nouveau/headers"
  -I"$ROOT/src/userspace/nvva"
  -I"$ROOT/tests"
)
FLAGS=(-std=c++17 -Wall -Wextra -Werror -UNDEBUG)
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_video_codecs.cpp" -o "$OUT/video_codecs"
"$OUT/video_codecs"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_hevc.cpp" "$ROOT/src/userspace/nvva/nvva_hevc.cpp" -o "$OUT/hevc"
"$OUT/hevc" "$ROOT/tests/data"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_vp9.cpp" -o "$OUT/vp9"
"$OUT/vp9" "$ROOT/tests/data"
echo "video codec host tests passed"
