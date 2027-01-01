# NVDriver

A macOS GPU driver stack for modern GSP-RM NVIDIA GPUs.

> [!NOTE]
> NVDriver is under active development. Use at your own risk and keep a working recovery path available.

#### Components

| Component | Role |
|---|---|
| `NVRMOpen.kext` | GSP-RM core, PCI/BAR management, firmware loading, display and native HDMI/DisplayPort SST audio |
| `NVGeForce.kext` | Darwin accelerator, command queues, and VRAM/GART paging |
| `NVMTLDriver.bundle` | Metal userspace plugin and AIR-to-NAK shader compiler over upstream Mesa |
| `NVVADriver.bundle` | AppleGVA and VideoToolbox support for H.264, HEVC and VP9 decoding (NVDEC) and H.264 and HEVC encoding (NVENC) |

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
- `-nvnomtl` (or the per-GPU `disable-metal` property) to disable NVIDIA graphics acceleration
- `nvrmbar1=max` or `nvrmbar1=<MiB>` (power of two) to resize BAR1 at boot (requires Resizable BAR and Above 4G Decoding in firmware)
- `-nvrmrtd3` to enable notebook runtime D3cold on Turing displayless GPUs (Ampere and newer enable it automatically when supported)
- `-nvrmnortd3` to disable notebook runtime D3cold and keep the GPU in P8 when idle
- `-nvrmnonvpcf` to disable notebook NVPCF cTGP and Dynamic Boost power management

#### Installation

Add these kexts to OpenCore `EFI/OC/Kexts` (`Kernel -> Add`) in this exact order.

1. `Lilu.kext`
2. [`AMFIAnchor.kext`](https://github.com/b00t0x/AMFIAnchor)
3. [`AMFIAnchorInjector.kext`](./assets/AMFIAnchorInjector.zip)

##### Download

- **Online:** Download [NVDriver.command](./NVDriver.command).
- **Offline:** Extract the Release or Debug ZIP from [GitHub Releases](https://github.com/lzhoang2801/NVDriver/releases/latest). Choose **2 - Offline** when prompted.

##### Fresh install from Recovery

1. Prepare your USB installer and copy the script or the extracted files to the USB drive or EFI partition.
2. Install macOS. When `macOS Installer` disappears from the OpenCore boot menu, boot into Recovery.
3. Open **Utilities → Terminal**. Run `ls /Volumes` to find your USB volume or EFI partition (mount EFI first). For a volume named `Onn`, run
   ```sh
   bash /Volumes/Onn/NVDriver.command
   ```
4. Select the macOS installation and confirm the target.
5. Restart into the selected macOS installation and complete Setup Assistant.

##### Install or update from macOS

In Terminal, run `bash ~/Downloads/NVDriver.command` or use the path where you saved the script. Enter your administrator password when prompted.
If macOS prompts for extension approval, open **System Settings -> Privacy & Security** and click **Allow**.

##### Uninstall

Run `bash NVDriver.command --uninstall` from macOS or Recovery. Confirm the target and restart when finished.

#### Credits

- [Apple](https://www.apple.com) for macOS
- [NVIDIA](https://www.nvidia.com) for [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
- [Mesa](https://gitlab.freedesktop.org/mesa/mesa) for `NIR`, `NAK`, `NIL`, and NVK graphics initialization
- [Acidanthera](https://github.com/acidanthera) for [MacKernelSDK](https://github.com/acidanthera/MacKernelSDK) and [Lilu](https://github.com/acidanthera/Lilu)
- [b00t0x](https://github.com/b00t0x) for [AMFIAnchor](https://github.com/b00t0x/AMFIAnchor)
- [mickys/nvenc](https://github.com/mickys/nvenc/tree/1e91845d6f37d8bce671d62c14f4390324da3659) for HEVC and VP9 decoding and NVENC bitstream setup
