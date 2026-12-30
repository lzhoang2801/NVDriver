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
| `NVK.bundle` | Experimental Vulkan through Mesa NVK and OpenGL through Zink |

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

#### Installation

Add these kexts to OpenCore `EFI/OC/Kexts` (`Kernel -> Add`) in this exact order.

1. `Lilu.kext`
2. `AMFIAnchor.kext`
3. [`NVDriverAnchor.kext`](./assets/NVDriverAnchor.zip)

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

##### Vulkan and OpenGL

The installer registers NVK in `/etc/vulkan/icd.d/` so **Vulkan** applications can discover it automatically. Run `vulkaninfo --summary` to check which GPUs are available.

If an application cannot find NVK, use `nvk` to point its Vulkan loader directly to the bundled driver manifest. For a macOS app, pass the executable inside the `.app` bundle.

```sh
"/Library/Application Support/NVK.bundle/Contents/Resources/nvk" "/Applications/MyApp.app/Contents/MacOS/MyApp"
```

The launcher preserves existing `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` values. If they point to another driver, unset them before retrying.

To use Zink for **OpenGL**, launch the application with `nvk --zink`. This affects only the application and its child processes.

```sh
"/Library/Application Support/NVK.bundle/Contents/Resources/nvk" --zink /path/to/opengl-app
```

macOS may block `DYLD_INSERT_LIBRARIES` for protected applications. Check `GL_RENDERER` to confirm Zink is active.

##### Uninstall

Run `bash NVDriver.command --uninstall` from macOS or Recovery. Confirm the target and restart when finished.

#### Credits

- [Apple](https://www.apple.com) for macOS
- [NVIDIA](https://www.nvidia.com) for [open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
- [Mesa](https://gitlab.freedesktop.org/mesa/mesa) for NIR, NAK, NIL, NVK, and Zink
- [Acidanthera](https://github.com/acidanthera) for [MacKernelSDK](https://github.com/acidanthera/MacKernelSDK) and [Lilu](https://github.com/acidanthera/Lilu)
- [b00t0x](https://github.com/b00t0x) for [AMFIAnchor](https://github.com/b00t0x/AMFIAnchor)
- [mickys/nvenc](https://github.com/mickys/nvenc/tree/1e91845d6f37d8bce671d62c14f4390324da3659) for HEVC and VP9 decoding and NVENC bitstream setup
