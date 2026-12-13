import re
import sys

LINE = re.compile(r'^\[trace_headers @ [0-9a-fx]+\] (\d+)\s+(\S+)\s+([01]*)\s*= (-?\d+)')
SIZE = re.compile(r'Frame:\s+size (\d+)x(\d+)\s+subsample (\d)x(\d)\s+bit_depth (\d+)\s+tiles (\d+)x(\d+)')


def new():
    return {}


frames = []
cur = None
for raw in open(sys.argv[1], errors='replace'):
    m = SIZE.search(raw)
    if m and cur is not None:
        cur['w'], cur['h'], cur['ssx'], cur['ssy'], cur['depth'] = (int(m.group(i)) for i in range(1, 6))
        continue
    m = LINE.match(raw.rstrip('\n'))
    if not m:
        continue
    off, name, bits, value = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
    if name == 'frame_marker':
        cur = new()
        frames.append(cur)
    if cur is None:
        continue
    cur[name] = value
    if name == 'header_size_in_bytes':
        cur['unc'] = (off + 16 + 7) // 8

for i, f in enumerate(frames):
    g = f.get
    if g('show_existing_frame'):
        print('frame %d showex=1 idx=%d' % (i, g('frame_to_show_map_idx', 0)))
        continue
    key = g('frame_type') == 0
    interp = 4 if g('is_filter_switchable') else g('raw_interpolation_filter_type', 0)
    print('frame %d showex=0 profile=%d key=%d show=%d er=%d intra=%d refresh=%d w=%d h=%d depth=%d '
          'ref=%d,%d,%d bias=%d,%d,%d hp=%d interp=%d rctx=%d par=%d ctx=%d reset=%d lf=%d sharp=%d q=%d '
          'dq=%d,%d,%d seg=%d segmap=%d segtemp=%d segdata=%d tcols=%d trows=%d comp=%d unc=%d' % (
              i, g('profile_low_bit', 0) | (g('profile_high_bit', 0) << 1), key, g('show_frame', 0), g('error_resilient_mode', 0),
              g('intra_only', 0), 255 if key else g('refresh_frame_flags', 0), f['w'], f['h'], f['depth'],
              g('ref_frame_idx[0]', 0), g('ref_frame_idx[1]', 0), g('ref_frame_idx[2]', 0),
              g('ref_frame_sign_bias[1]', 0), g('ref_frame_sign_bias[2]', 0), g('ref_frame_sign_bias[3]', 0),
              g('allow_high_precision_mv', 0), interp, g('refresh_frame_context', 0),
              g('frame_parallel_decoding_mode', 0), g('frame_context_idx', 0), g('reset_frame_context', 0),
              g('loop_filter_level', 0), g('loop_filter_sharpness', 0), g('base_q_idx', 0),
              g('delta_q_y_dc.delta_q', 0), g('delta_q_uv_dc.delta_q', 0), g('delta_q_uv_ac.delta_q', 0),
              g('segmentation_enabled', 0), g('segmentation_update_map', 0), g('segmentation_temporal_update', 0),
              g('segmentation_update_data', 0), g('tile_cols_log2', 0), g('tile_rows_log2', 0),
              g('header_size_in_bytes', 0), f['unc']))
