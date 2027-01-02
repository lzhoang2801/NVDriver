# Mesa NAK Patches

Pinned upstream Mesa submodule commit: `237a6ae3ac5b6217c9011d62b8f04e042ec51674`.

These `git format-patch` series files are staged automatically into the build
output directory (`<out-dir>/patched-mesa/`) by `tools/build_mesa_nak.py` so the
upstream `mesa/` submodule remains unmodified. Pass `--patch-dir ""` or set
`MESA_PATCH_DIR=""` to build unmodified upstream Mesa instead.

Note: all patches must target files under `src/nouveau/compiler/`.

## Patch list

- `0001-nak-fix-inverted-pred-WAW-latency-fallback-and-SM120.patch`
- `0002-nak-fix-postpass-pred-hazards-QMD-clamp-and-SM70-dst.patch`
- `0003-nak-use-weak-global-memory-order-and-elide-shared-on.patch`
- `0004-nak-tune-prepass-latency-estimate-and-add-dual-compi.patch`
- `0005-nak-fold-no-op-zext-PRMT-and-hoist-immediate-copies.patch`
- `0006-nak-skip-unused-LOOP_CONT-sync-and-pin-uniform-64-bi.patch`
- `0007-nak-add-NIR-math-scratch-array-and-compute-lowering-.patch`
