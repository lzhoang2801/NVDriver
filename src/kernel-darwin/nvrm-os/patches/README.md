# OGKM Patches

Pinned upstream `open-gpu-kernel-modules` submodule commit: `e6a2e01579fbbd1ca2ed43fef2ee2589e9bd8bd9`.

These `git format-patch` series files are staged automatically into the build
work directory (`<work-dir>/patched-ogkm/`) by `tools/build_ogkm_core.py` so the
upstream `open-gpu-kernel-modules/` submodule remains unmodified. Pass
`--patch-dir ""` or set `OGKM_PATCH_DIR=""` to build unmodified upstream OGKM.

## Patch list

- `0001-rm-timer-clear-pOSTmrCBdata-after-destroying-OS-time.patch`
- `0002-rm-fifo-free-RPC-allocation-on-kchangrpapiConstruct_.patch`
- `0003-rm-disp-avoid-lockless-NotifShare-iteration-in-kdisp.patch`
- `0004-nvkms-restore-RG-semaphore-vblank-interrupts-on-unch.patch`
- `0005-nvkms-recompute-EVO-pushbuffer-free-space-immediatel.patch`
- `0006-nvkms-keep-the-eDP-panel-powered-across-the-first-mo.patch`
- `0007-rm-describe-the-UEFI-console-where-the-firmware-scan.patch`
- `0008-nvkms-inherit-the-head-the-firmware-lit-on-the-first.patch`
