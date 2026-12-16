# NVDriver

A macOS GPU driver stack for modern GSP-RM NVIDIA GPUs, built over unmodified upstream [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) and [Mesa](https://gitlab.freedesktop.org/mesa/mesa) (`NIR` / `NAK` / `NIL`).

> [!NOTE]
> NVDriver is under active development. Use at your own risk and keep a working recovery path available.

#### Components

| Component | Role |
|---|---|
| `NVRMOpen.kext` | GSP-RM core, PCI/BAR management, and firmware loader over upstream OGKM |
| `NVGeForce.kext` | Darwin accelerator, command queues, and VRAM/GART paging |
| `NVMTLDriver.bundle` | Metal userspace plugin and AIR-to-NAK shader compiler over upstream Mesa |
| `NVGLDriver.bundle` | Native zero-Metal OpenGL 4.1 userspace plugin and PPStream-to-NAK compiler over upstream Mesa |
| `NVVADriver.bundle` | Hardware H.264 decoding through NVDEC, AppleGVA and VideoToolbox |

#### Compatibility

NVDriver is compatible with macOS Ventura 13 up to macOS Tahoe 26.

Supported GSP-RM NVIDIA GPU architectures:

| Architecture | Chip Families |
|---|---|
| Turing | `TU10x` / `TU11x` |
| Ampere | `GA10x` |
| Ada Lovelace | `AD10x` |
| Blackwell | `GB10x` / `GB20x` |

#### Boot Arguments

- `-nvrmoff` to disable `NVRMOpen`
- `-nvrmdbg` to enable debug logging (Debug builds)
- `-nvnomtl` to disable Metal plugin registration on `NVGeForce`
- `-nvglmetal` to fall back from `NVGLDriver` to `AppleMetalOpenGLRenderer` for OpenGL
- `nvrmbar1=max` or `nvrmbar1=<MiB>` (power of two) to resize BAR1 at boot (requires Resizable BAR and Above 4G Decoding in firmware)

#### Installation

1. Add kexts to OpenCore `EFI/OC/Kexts` (`Kernel -> Add`) in this exact order:
   1. `Lilu.kext`
   2. `AMFIAnchor.kext`
   3. [`NVDriverAnchor.kext`](./assets/NVDriverAnchor.zip)
2. From the extracted release folder, install the kexts and GPU bundles:
   ```sh
   sudo rm -rf /Library/Extensions/NVRMOpen.kext /Library/Extensions/NVGeForce.kext /Library/GPUBundles/NVMTLDriver.bundle /Library/GPUBundles/NVGLDriver.bundle /Library/GPUBundles/NVVADriver.bundle
   sudo ditto NVRMOpen.kext /Library/Extensions/NVRMOpen.kext
   sudo ditto NVGeForce.kext /Library/Extensions/NVGeForce.kext
   sudo ditto NVMTLDriver.bundle /Library/GPUBundles/NVMTLDriver.bundle
   sudo ditto NVGLDriver.bundle /Library/GPUBundles/NVGLDriver.bundle
   sudo ditto NVVADriver.bundle /Library/GPUBundles/NVVADriver.bundle
   sudo chown -R root:wheel /Library/Extensions/NVRMOpen.kext /Library/Extensions/NVGeForce.kext /Library/GPUBundles/NVMTLDriver.bundle /Library/GPUBundles/NVGLDriver.bundle /Library/GPUBundles/NVVADriver.bundle
   sudo chmod -R 755 /Library/Extensions/NVRMOpen.kext /Library/Extensions/NVGeForce.kext /Library/GPUBundles/NVMTLDriver.bundle /Library/GPUBundles/NVGLDriver.bundle /Library/GPUBundles/NVVADriver.bundle
   sudo xattr -cr /Library/Extensions/NVRMOpen.kext /Library/Extensions/NVGeForce.kext /Library/GPUBundles/NVMTLDriver.bundle /Library/GPUBundles/NVGLDriver.bundle /Library/GPUBundles/NVVADriver.bundle
   sudo kmutil load -p /Library/Extensions/NVRMOpen.kext -p /Library/Extensions/NVGeForce.kext
   ```
   If macOS prompts for extension approval, open **System Settings -> Privacy & Security** and click **Allow** (or run `sudo kmutil rebuild` if already approved).
3. Reboot.

To uninstall, remove the installed bundles and rebuild the `AuxKC`:

```sh
sudo rm -rf /Library/Extensions/NVRMOpen.kext /Library/Extensions/NVGeForce.kext /Library/GPUBundles/NVMTLDriver.bundle /Library/GPUBundles/NVGLDriver.bundle /Library/GPUBundles/NVVADriver.bundle
sudo kmutil rebuild
```

#### Credits

- [Apple](https://www.apple.com) for macOS
- [NVIDIA](https://www.nvidia.com) for [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
- [Mesa](https://gitlab.freedesktop.org/mesa/mesa) for `NIR`, `NAK`, and `NIL`
- [Acidanthera](https://github.com/acidanthera) for [MacKernelSDK](https://github.com/acidanthera/MacKernelSDK) and [Lilu](https://github.com/acidanthera/Lilu)
- [b00t0x](https://github.com/b00t0x) for [AMFIAnchor](https://github.com/b00t0x/AMFIAnchor)
