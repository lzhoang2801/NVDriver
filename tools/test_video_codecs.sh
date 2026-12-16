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
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_video_codecs.cpp" "$ROOT/src/userspace/nvva/nvva_h264.cpp" -o "$OUT/video_codecs"
"$OUT/video_codecs"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_hevc.cpp" "$ROOT/src/userspace/nvva/nvva_hevc.cpp" -o "$OUT/hevc"
"$OUT/hevc" "$ROOT/tests/data"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_vp9.cpp" -o "$OUT/vp9"
"$OUT/vp9" "$ROOT/tests/data"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_encode.cpp" "$ROOT/src/userspace/nvva/nvva_encode.cpp" -o "$OUT/encode"
"$OUT/encode" "$OUT"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_encode_avd.cpp" "$ROOT/src/userspace/nvva/nvva_encode.cpp" \
  -framework IOKit -framework CoreFoundation -o "$OUT/encode_avd"
"$OUT/encode_avd"
VA="$ROOT/src/userspace/nvva"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_encode_gva.cpp" "$VA/nvva_vt.mm" \
  "$VA/nvva_encode.cpp" "$VA/nvva_h264.cpp" "$VA/nvva_hevc.cpp" \
  -framework IOKit -framework CoreFoundation -framework IOSurface -framework CoreMedia -o "$OUT/encode_gva"
"$OUT/encode_gva"
clang++ "${FLAGS[@]}" "${INC[@]}" "$ROOT/tests/test_tu10x.cpp" "$ROOT/src/userspace/nvva/nvva_encode.cpp" -o "$OUT/tu10x"
python3 -B "$ROOT/tests/test_tu10x.py" "$OUT/tu10x"
clang++ "${FLAGS[@]}" -O2 "${INC[@]}" "$ROOT/tests/test_tu10x_geometry.cpp" "$ROOT/src/userspace/nvva/nvva_encode.cpp" -o "$OUT/tu10x_geometry"
"$OUT/tu10x_geometry" "$OUT"
for mode in 66-0 77-0 77-1 100-1 1-1 2-1; do
  profile=${mode%-*}
  cabac=${mode#*-}
  codec=h264
  if ((profile < 66)); then codec=hevc; fi
  trace="$OUT/tu-$mode.trace"
  ffmpeg -nostdin -v info -skip_frame all -f "$codec" -i "$OUT/tu-$mode" -map 0:v -c copy -bsf:v trace_headers -f null - 2>"$trace"
  if grep -E 'trace_headers.*(Failed to read unit|out of range)|Error applying bitstream filters' "$trace"; then exit 1; fi
  if [[ "$codec" == h264 ]]; then
    grep -Eq " profile_idc .* = $profile$" "$trace"
    grep -Eq ' level_idc .* = 41$' "$trace"
    grep -Eq " entropy_coding_mode_flag .* = $cabac$" "$trace"
    grep -Eq ' num_ref_idx_l0_default_active_minus1 .* = 2$' "$trace"
    grep -Eq ' frame_crop_right_offset .* = 5$' "$trace"
    grep -Eq ' frame_crop_bottom_offset .* = 1$' "$trace"
    if ((profile == 100)); then grep -Eq ' transform_8x8_mode_flag .* = 1$' "$trace"; fi
  else
    grep -Eq " general_profile_idc .* = $profile$" "$trace"
    grep -Eq ' general_level_idc .* = 120$' "$trace"
    grep -Eq ' conf_win_right_offset .* = 5$' "$trace"
    grep -Eq ' conf_win_bottom_offset .* = 1$' "$trace"
    grep -Eq " bit_depth_luma_minus8 .* = $((2*(profile-1)))$" "$trace"
  fi
done
echo "TU10x trace_headers passed for six profile and entropy combinations"
for profile in 66 77 100 1 2; do
  codec=h264
  if ((profile < 66)); then codec=hevc; fi
  trace="$OUT/profile$profile.trace"
  ffmpeg -nostdin -v info -skip_frame all -f "$codec" -i "$OUT/profile$profile.$codec" -map 0:v -c copy -bsf:v trace_headers -f null - 2>"$trace"
  if grep -E 'trace_headers.*(Failed to read unit|out of range)|Error applying bitstream filters' "$trace"; then exit 1; fi
  if [[ "$codec" == h264 ]]; then
    grep -Eq " profile_idc .* = $profile$" "$trace"
    grep -Eq ' frame_crop_bottom_offset .* = 4$' "$trace"
    grep -Eq " entropy_coding_mode_flag .* = $((profile!=66))$" "$trace"
    grep -Eq ' pic_order_cnt_type .* = 2$' "$trace"
    if ((profile == 100)); then grep -Eq ' transform_8x8_mode_flag .* = 1$' "$trace"; fi
  else
    grep -Eq " general_profile_idc .* = $profile$" "$trace"
    grep -Eq ' Video Parameter Set' "$trace"
    grep -Eq ' conf_win_bottom_offset .* = 4$' "$trace"
    grep -Eq " bit_depth_luma_minus8 .* = $((2*(profile-1)))$" "$trace"
    grep -Eq " transform_skip_enabled_flag .* = $((profile==1))$" "$trace"
    grep -Eq ' sign_data_hiding_enabled_flag .* = 0$' "$trace"
  fi
  grep -Eq ' slice_qp_delta .* = 0$' "$trace"
done
echo "NVENC validation, packing, AVD callbacks and five trace_headers profiles passed"
echo "video codec host tests passed"
