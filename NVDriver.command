#!/bin/bash
# Install or uninstall NVDriver from macOS or Recovery.
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C
unset CDPATH
umask 077

fail() {
    printf 'NVDriver: %s\n' "$*" >&2
    exit 1
}

plist() {
    plutil -extract "$2" raw -o - "$1"
}

coretypes=/System/Library/CoreServices/CoreTypes.bundle/Contents/Library
bridge=AMDRadeonVADriver2
encoder="$coretypes/NVVADriver.bundle/Contents/MacOS/NVVADriver"
angle_agent=/Library/LaunchAgents/com.lzhoang2801.nvdriver.angle.plist
nvk="/Library/Application Support/NVK.bundle"
nvk_library="$nvk/Contents/MacOS/libvulkan.1.dylib"
nvk_icd=/private/etc/vulkan/icd.d/nvk_nvdriver_icd.json
components=(/Library/Extensions/NVRMOpen.kext /Library/Extensions/NVGeForce.kext
            "$coretypes/NVMTLDriver.bundle" "$coretypes/NVVADriver.bundle" "$nvk")
paths=("${components[@]}" /Library/GPUBundles/NVMTLDriver.bundle /Library/GPUBundles/NVVADriver.bundle
       "/Library/GPUBundles/$bridge.bundle" "$angle_agent" "$nvk_icd")
changed=()
mounted=()
uninstall=0
stage_dir=
download_dir=
offline_dir=

cleanup() {
    local i dest saved new keep=0
    trap '' HUP INT TERM
    set +e
    if [[ -n "$stage_dir" ]]; then
        for ((i=${#changed[@]}-1; i>=0; i--)); do
            dest="$target_root${changed[i]}"
            new="$stage_dir/new${changed[i]}"
            saved="$stage_dir/old.$i"
            if (( ! uninstall )) && [[ ! -L "$new" && ! -e "$new" ]]; then
                mv "$dest" "$new" || keep=1
            fi
            if [[ -L "$saved" || -e "$saved" ]]; then
                [[ ! -L "$dest" && ! -e "$dest" ]] && mv "$saved" "$dest" || keep=1
            fi
        done
        if (( keep )); then
            echo "Check remaining driver files in $stage_dir." >&2
        else
            rm -rf "$stage_dir"
        fi
    fi
    for ((i=${#mounted[@]}-1; i>=0; i--)); do
        diskutil unmount "${mounted[i]}" >/dev/null || echo "Could not unmount ${mounted[i]}." >&2
    done
    if [[ -n "$download_dir" ]] && ! umount "$download_dir"; then
        echo "Could not clean up $temp_dir." >&2
        return
    fi
    rm -rf "$temp_dir"
}

has_driver() {
    local item name bundle executable
    for item in "${components[@]}"; do
        name=${item##*/}
        bundle="$1/$name"
        executable=${name%.*}
        if [[ "$item" = "$nvk" ]]; then
            # Releases before NVK shipped only the Metal and video bundles.
            [[ -e "$bundle" || -L "$bundle" ]] || continue
            executable=${nvk_library##*/}
        fi
        [[ ! -L "$bundle" && -f "$bundle/Contents/Info.plist" && -f "$bundle/Contents/MacOS/$executable" ]] || return 1
    done
    [[ -f "$1/NVMTLDriver.bundle/Contents/Frameworks/libnvair2nak.dylib" ]]
}

find_release() {
    local repo=lzhoang2801/NVDriver json="$temp_dir/release.json"
    local status count i

    echo "Checking GitHub for the latest release..." >&2
    status=$(curl -q --proto '=https' -sSL --connect-timeout 5 --max-time 10 \
        -H 'Accept: application/vnd.github+json' -o "$json" -w '%{http_code}' \
        "https://api.github.com/repos/$repo/releases/latest") || return 1
    case "$status" in
        200) ;;
        404) echo "No public NVDriver release is available on GitHub." >&2; return 1 ;;
        *) echo "GitHub returned HTTP $status." >&2; return 1 ;;
    esac
    if ! count=$(plist "$json" assets 2>/dev/null) || [[ ! "$count" =~ ^[0-9]+$ ]]; then
        echo "Invalid release information from GitHub." >&2
        return 1
    fi
    for ((i=0; i<count; i++)); do
        url=$(plist "$json" "assets.$i.browser_download_url") || continue
        if [[ "$url" = "https://github.com/$repo/releases/download/"*/* &&
              "${url##*/}" =~ ^NVDriver-[0-9]+\.[0-9]+\.[0-9]+-RELEASE\.zip$ ]]; then
            if ! digest=$(plist "$json" "assets.$i.digest" 2>/dev/null) ||
               [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
                echo "The release ZIP has no valid SHA-256 digest." >&2
                return 1
            fi
            tag=$(plist "$json" tag_name 2>/dev/null) || tag=
            tag=${tag//[[:cntrl:]]/?}
            return 0
        fi
    done
    echo "The latest release does not include an NVDriver release ZIP." >&2
    return 1
}

show_offline_source() {
    local LC_ALL=en_US.UTF-8
    local label="  2) Offline — use files from " path=${offline_dir//[[:cntrl:]]/?} columns
    read -r _ columns < <(stty size 2>/dev/null) && (( columns > 0 )) || columns=80
    local width=$((columns - ${#label})) display=$path
    if (( width < 2 )); then
        echo "  2) Offline"
        return
    fi
    if (( ${#path} > width )) && [[ "$path" =~ ^(/[^/]+/[^/]+)/.+/ ]]; then
        display="${BASH_REMATCH[1]}/…/${path##*/}"
    fi
    if (( ${#display} > width )); then
        local head=$((width / 3))
        display="${path:0:head}…${path:head+1-width}"
    fi
    printf '%s%s\n' "$label" "$display"
}

choose_driver() {
    local choice tag url digest actual default=1
    if has_driver "$PWD"; then
        offline_dir=$PWD
    elif [[ ! "$PWD" -ef "$script_dir" ]] && has_driver "$script_dir"; then
        offline_dir=$script_dir
    fi
    if ! find_release; then
        [[ -n "$offline_dir" ]] || fail "Retry later or extract the complete NVDriver ZIP for offline installation."
        default=2
    fi
    while [[ -n "$offline_dir" ]]; do
        if (( default == 1 )); then
            echo "  1) Online  — download the latest release${tag:+ ($tag)}"
        else
            echo "  1) Retry Online"
        fi
        show_offline_source
        read -r -p "Choose a source [1/2] or Q to cancel: " choice || exit 1
        case "${choice:-$default}" in
            1) if (( default == 1 )) || find_release; then break; fi ;;
            2) return 0 ;;
            q|Q) echo "Cancelled."; exit 0 ;;
            *) echo "Enter 1, 2 or Q." >&2 ;;
        esac
    done

    mkdir "$temp_dir/download"
    mount_tmpfs -s 512m "$temp_dir/download" || fail "Cannot prepare temporary storage."
    download_dir="$temp_dir/download"
    archive=${url##*/}
    echo "Downloading NVDriver${tag:+ ($tag)}..."
    curl -q --proto '=https' -fL --progress-bar --connect-timeout 10 --retry 2 --retry-max-time 60 \
        --max-time 600 -o "$download_dir/$archive" "$url" || fail "Download failed."
    if command -v sha256 >/dev/null; then
        actual=$(sha256 -q "$download_dir/$archive")
    else
        actual=$(tar -cf - --format=mtree --options='!all,sha256' -C "$download_dir" "$archive") &&
            actual=${actual##*sha256digest=}
    fi || fail "Cannot calculate SHA-256 for $archive."
    [[ "sha256:$actual" = "$digest" ]] || fail "SHA-256 mismatch for $archive."
}

read_volume() {
    diskutil info -plist "$1" > "$info" &&
        [[ "$(plist "$info" DeviceIdentifier)" = "$1" && "$(plist "$info" APFSVolumeGroupID)" = "$2" ]]
}

mount_volume() {
    local volume=$1 group=$2 role=$3
    read_volume "$volume" "$group" || return 1
    if [[ "$(plist "$info" Locked)" = true ]]; then
        echo "Unlock $volume in Disk Utility and run NVDriver again." >&2
        return 1
    fi
    mount_point=$(plist "$info" MountPoint) || return 1
    if [[ -z "$mount_point" ]]; then
        if [[ "$role" = System ]]; then
            diskutil mount readOnly "$volume" >/dev/null || return 1
        else
            diskutil mount "$volume" >/dev/null || return 1
        fi
        mounted+=("$volume")
        read_volume "$volume" "$group" || return 1
        mount_point=$(plist "$info" MountPoint) || return 1
    fi
    [[ "$mount_point" = /* && "$mount_point" != / && ! "$mount_point" =~ [[:cntrl:]] &&
       "$(cd -P "$mount_point" && pwd -P)" = "$mount_point" ]]
}

read_macos() {
    local file="$1/System/Library/CoreServices/SystemVersion.plist"
    version=$(plist "$file" ProductVersion 2>/dev/null) || return 1
    build=$(plist "$file" ProductBuildVersion 2>/dev/null) || return 1
    [[ "$version" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ && "$build" =~ ^[0-9][0-9][A-Z][0-9]+[a-z]?$ ]] || return 1
    case "${version%%.*}:${build:0:2}" in
        13:22|14:23|15:24|26:25) ;;
        *) echo "Unsupported macOS $version ($build)." >&2; return 1 ;;
    esac
    collections="$1/System/Library/KernelCollections"
    [[ -s "$collections/BootKernelExtensions.kc" && -s "$collections/SystemKernelExtensions.kc" ]]
}

list_system() {
    local key=$1 group size i disk role system_volume= data_volume= name
    group=$(plist "$groups" "$key.APFSVolumeGroupUUID")
    [[ "$group" =~ ^[[:xdigit:]-]{36}$ ]] || fail "Invalid APFS group identifier."
    size=$(plist "$groups" "$key.Volumes")
    for ((i=0; i<size; i++)); do
        disk=$(plist "$groups" "$key.Volumes.$i.DeviceIdentifier")
        role=$(plist "$groups" "$key.Volumes.$i.Role")
        [[ "$disk" =~ ^disk[0-9]+s[0-9]+$ ]] || fail "Invalid APFS device."
        case "$role" in
            System) [[ -z "$system_volume" ]] || fail "Ambiguous System volumes in $group."; system_volume=$disk ;;
            Data)   [[ -z "$data_volume" ]] || fail "Ambiguous Data volumes in $group."; data_volume=$disk ;;
        esac
    done
    if [[ -z "$system_volume" || -z "$data_volume" ]]; then
        echo "Skipping incomplete APFS group $group." >&2
        return
    fi
    if ! mount_volume "$system_volume" "$group" System; then
        echo "Skipping inaccessible System volume $system_volume." >&2
        return
    fi
    name=$(plist "$info" VolumeName)
    name=${name//[[:cntrl:]]/?}
    if ! read_macos "$mount_point"; then
        echo "Skipping $name ($system_volume). Unsupported or incomplete macOS installation." >&2
        return
    fi
    if ! read_volume "$data_volume" "$group" || [[ "$(plist "$info" Locked)" != false ]]; then
        echo "Skipping $system_volume. Check $data_volume and unlock it in Disk Utility." >&2
        return
    fi
    system_volumes[count]=$system_volume
    data_volumes[count]=$data_volume
    group_ids[count]=$group
    system_roots[count]=$mount_point
    versions[count]=$version
    builds[count]=$build
    count=$((count+1))
    echo "  $count) $name  macOS $version ($build)  System $system_volume  Data $data_volume"
}

choose_system() {
    local groups="$temp_dir/groups.plist" count=0 containers entries c g choice=1 index
    local system_volumes data_volumes group_ids system_roots versions builds
    echo "Recovery — installed macOS systems"
    diskutil apfs listVolumeGroups -plist > "$groups" || fail "Cannot list APFS volume groups."
    containers=$(plist "$groups" Containers)
    for ((c=0; c<containers; c++)); do
        entries=$(plist "$groups" "Containers.$c.VolumeGroups")
        for ((g=0; g<entries; g++)); do
            list_system "Containers.$c.VolumeGroups.$g"
        done
    done
    (( count > 0 )) || fail "No supported macOS installation found."
    if (( count > 1 )); then
        while :; do
            read -r -p "Select a system by number, or press Return to cancel: " choice || exit 1
            [[ -n "$choice" ]] || { echo "Cancelled."; exit 0; }
            if [[ "$choice" =~ ^[1-9][0-9]{0,4}$ ]] && (( choice <= count )); then break; fi
            echo "Enter a number from 1 to $count." >&2
        done
    fi
    index=$((choice-1))
    system_volume=${system_volumes[index]}
    data_volume=${data_volumes[index]}
    group_id=${group_ids[index]}
    system_root=${system_roots[index]}
    version=${versions[index]}
    build=${builds[index]}
}

select_target() {
    local answer action=Install
    if (( recovery )); then
        choose_system
    else
        echo "Running macOS — boot Recovery to select another system."
        system_root=
        read_macos "$system_root" || fail "Unsupported or incomplete macOS installation."
        diskutil info -plist / > "$info"
        group_id=$(plist "$info" APFSVolumeGroupID)
        system_volume=$(plist "$info" DeviceIdentifier)
        diskutil info -plist /System/Volumes/Data > "$info"
        data_volume=$(plist "$info" DeviceIdentifier)
    fi
    echo "Target: macOS $version ($build), System $system_volume, Data $data_volume"
    if (( uninstall )); then action=Uninstall; fi
    read -r -p "$action NVDriver? [y/N] " answer || exit 1
    case "$answer" in y|Y|yes|YES) ;; *) echo "Cancelled."; exit 0 ;; esac
}

mount_target() {
    local expected_version=$version expected_build=$build
    read_volume "$system_volume" "$group_id" && [[ "$(plist "$info" MountPoint)" = "${system_root:-/}" ]] ||
        fail "System volume changed."
    read_macos "$system_root" && [[ "$version" = "$expected_version" && "$build" = "$expected_build" ]] ||
        fail "Target version or kernel collections changed."
    mount_volume "$data_volume" "$group_id" Data || fail "Cannot mount the selected Data volume."
    [[ "$(plist "$info" WritableVolume)" = true ]] || fail "Data volume $data_volume is read-only."
    [[ "$(plist "$info" GlobalPermissionsEnabled)" = true ]] ||
        fail "Enable file ownership on $data_volume before modifying kernel extensions."
    data_root=$mount_point
    if (( recovery )); then
        [[ "$data_root" != "$system_root" && "$data_root" != /System/Volumes/Data ]] || fail "Invalid Recovery target."
        [[ "$(cd -P "$collections" && pwd -P)" = "$collections" ]] || fail "Invalid kernel collection directory."
        target_root=$data_root
    else
        [[ "$data_root" = /System/Volumes/Data ]] || fail "Cannot confirm the running Data volume."
        target_root=
    fi
    library="$target_root/Library"
}

verify_signature() {
    local requirement="identifier \"com.lzhoang2801.$2\" and certificate leaf = H\"6499b1646836cfddef9dad31b8a2e877c005560d\""
    codesign --verify --deep --strict -R="$requirement" "$1"
}

is_driver_path() {
    local dest="$target_root$1" name=${1##*/} binary="Contents/MacOS/$bridge" extra
    if [[ -L "$dest" ]]; then
        [[ "$1" = /Library/GPUBundles/NV*.bundle && "$(stat -f %Y "$dest")" = "$coretypes/$name" ]]
    elif [[ "$1" = "$angle_agent" ]]; then
        [[ -f "$dest" && "$(plist "$dest" Label 2>/dev/null || true)" = com.lzhoang2801.nvdriver.angle ]]
    elif [[ "$1" = "$nvk_icd" ]]; then
        [[ -f "$dest" && "$(plist "$dest" ICD.library_path 2>/dev/null || true)" = "$nvk_library" ]]
    elif [[ "$name" = "$bridge.bundle" ]]; then
        [[ ! -L "$dest/Contents" && ! -L "$dest/Contents/MacOS" ]] || return 1
        if [[ ! -L "$dest/$binary" ]]; then
            [[ -f "$dest/$binary" && ! -L "$dest/Contents/Info.plist" ]] || return 1
            verify_signature "$dest" NVVADriver.HEVCBridge
            return
        fi
        [[ "$(stat -f %Y "$dest/$binary")" = "$encoder" ]] || return 1
        extra=$(cd "$dest" && find . -mindepth 1 ! -path ./Contents ! -path ./Contents/MacOS ! -path "./$binary") &&
            [[ -z "$extra" ]]
    else
        [[ ! -L "$dest/Contents" && ! -L "$dest/Contents/Info.plist" && -f "$dest/Contents/Info.plist" &&
           "$(plist "$dest/Contents/Info.plist" CFBundleIdentifier)" = "com.lzhoang2801.${name%.*}" ]]
    fi
}

prepare_target() {
    local dir item dest found=0
    [[ -d "$library" && ! -L "$library" ]] || fail "Missing target Library."
    dest="$target_root$coretypes"
    [[ "$(cd -P "$dest" && pwd -P)" = "$dest" ]] || fail "Invalid target: $dest"
    for dir in /Library/Extensions /Library/GPUBundles /Library/KernelCollections /Library/LaunchAgents \
               "${nvk%/*}" /private /private/etc /private/etc/vulkan "${nvk_icd%/*}"; do
        dest="$target_root$dir"
        [[ ! -L "$dest" && ( ! -e "$dest" || -d "$dest" ) ]] || fail "Invalid target: $dest"
        if (( ! uninstall )) && [[ "$dir" = /Library/* && ! -d "$dest" ]]; then mkdir -m 755 "$dest"; fi
    done
    for item in "${paths[@]}"; do
        dest="$target_root$item"
        [[ -L "$dest" || -e "$dest" ]] || continue
        is_driver_path "$item" || fail "Refusing to modify an unrecognized item at $dest."
        found=1
    done
    if (( uninstall && ! found )); then
        echo "NVDriver is not installed on this system."
        exit 0
    fi
    stage_dir=$(mktemp -d "$library/.NVDriver.XXXXXXXX")
    if (( ! uninstall )); then stage_driver; fi
}

build_auxkc() {
    local root=$target_root relative="/Library/${stage_dir##*/}"
    local auxkc="$library/KernelCollections/AuxiliaryKernelExtensions.kc"
    local options=() entries name kmutil_help
    [[ ! -L "$auxkc" && ( ! -e "$auxkc" || -f "$auxkc" ) ]] || fail "Invalid AuxKC path."
    # kmutil strips the volume root from bundle paths resolved through APFS firmlinks.
    if [[ "$system_root$relative" -ef "$stage_dir" ]]; then
        root=$system_root
    fi
    kmutil_help=$(kmutil help create 2>/dev/null || true)
    if [[ "$kmutil_help" = *--authentication* ]]; then
        options+=(--authentication)
    fi
    if (( ! uninstall )); then
        options+=(-p "$root/Library/Extensions/NVRMOpen.kext" -p "$root/Library/Extensions/NVGeForce.kext")
    fi
    if [[ "$kmutil_help" = *--allow-missing-kdk* ]]; then
        options+=(--allow-missing-kdk)
    fi
    ln -s "$collections" "$stage_dir/parents"
    kmutil create --new aux --arch x86_64 --volume-root "$root/" \
        --boot-path "$relative/parents/BootKernelExtensions.kc" \
        --system-path "$relative/parents/SystemKernelExtensions.kc" \
        --auxiliary-path "$relative/new.kc" ${options[@]+"${options[@]}"} ||
        fail "Cannot rebuild the AuxKC. Check the kmutil error above."
    entries=$(kmutil inspect -A "$stage_dir/new.kc") || fail "Cannot inspect the new AuxKC."
    [[ "$entries" != *$'\t/Volumes/'* ]] || fail "The new AuxKC contains Recovery mount paths."
    for name in NVRMOpen NVGeForce; do
        if [[ "$entries" = *"com.lzhoang2801.$name"[[:space:]]* ]]; then
            (( ! uninstall )) || fail "The new AuxKC still contains $name.kext."
        elif (( ! uninstall )); then
            fail "The new AuxKC is missing $name.kext."
        fi
    done
    chmod 744 "$stage_dir/new.kc"
    mv -f "$stage_dir/new.kc" "$auxkc"
}

stage_driver() {
    local item name bundle source=$offline_dir
    local payload="$stage_dir/payload" new="$stage_dir/new" links="$stage_dir/new/Library/GPUBundles"
    mkdir -p "$payload" "$new/Library/Extensions" "$new$coretypes" "$new${nvk%/*}"
    if [[ -n "$download_dir" ]]; then
        unzip -q "$download_dir/$archive" '*.kext/*' '*.bundle/*' -d "$payload" || fail "Cannot extract $archive."
        source=$payload
    fi

    has_driver "$source" || fail "Incomplete NVDriver files."
    for item in "${components[@]}"; do
        name=${item##*/}
        bundle="$payload/$name"
        if [[ "$item" = "$nvk" && ! -e "$source/$name" ]]; then
            [[ ! -e "$target_root$nvk" && ! -e "$target_root$nvk_icd" ]] || fail "This release is missing NVK.bundle."
            continue
        fi
        if [[ -z "$download_dir" ]]; then
            ditto --norsrc --noextattr --noacl "$source/$name" "$bundle"
        fi
        [[ -z "$(find "$bundle" ! -type d ! -type f -print)" ]] || fail "Unexpected link in $name."
        verify_signature "$bundle" "${name%.*}" || fail "Signature verification failed for $name."
        chown -R root:wheel "$bundle"
        chmod -R 755 "$bundle"
        mv "$bundle" "$new$item"
    done

    if [[ -d "$new$nvk" ]]; then
        # The loader resolves relative library paths against the manifest directory.
        mkdir -p "$new${nvk_icd%/*}"
        plutil -replace ICD.library_path -string "$nvk_library" -o "$new$nvk_icd" \
            "$new$nvk/Contents/Resources/${nvk_icd##*/}"
        chown root:wheel "$new$nvk_icd"
        chmod 644 "$new$nvk_icd"
        (umask 022; mkdir -p "$target_root${nvk_icd%/*}")
    fi

    # Links must resolve on the next boot, without the Recovery mount point.
    (
        umask 022
        mkdir -p "$links/$bridge.bundle/Contents/MacOS" "$new/Library/LaunchAgents"
        ln -s "$coretypes/NVMTLDriver.bundle" "$coretypes/NVVADriver.bundle" "$links/"
        ln -s "$encoder" "$links/$bridge.bundle/Contents/MacOS/$bridge"
        cat > "$new$angle_agent" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.lzhoang2801.nvdriver.angle</string>
    <key>LimitLoadToSessionType</key>
    <string>Aqua</string>
    <key>ProgramArguments</key>
    <array>
        <string>/bin/launchctl</string>
        <string>setenv</string>
        <string>ANGLE_FEATURE_OVERRIDES_DISABLED</string>
        <string>disableMetalOnNvidia</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
</dict>
</plist>
EOF
        chown root:wheel "$new$angle_agent"
        chmod 644 "$new$angle_agent"
    )
}

apply_driver() {
    local item dest i
    if (( ! uninstall )); then echo "Installing NVDriver on macOS $version ($system_volume)..."; fi
    for item in "${paths[@]}"; do
        dest="$target_root$item"
        if (( ! uninstall )) && [[ "$item" = "$nvk" || "$item" = "$nvk_icd" ]]; then
            [[ -e "$stage_dir/new$item" ]] || continue
        fi
        i=${#changed[@]}
        changed+=("$item")
        if [[ -L "$dest" || -e "$dest" ]]; then mv "$dest" "$stage_dir/old.$i"; fi
        if (( ! uninstall )); then mv "$stage_dir/new$item" "$dest"; fi
    done
    build_auxkc
    changed=()
    if (( uninstall )); then
        echo "NVDriver uninstalled. Restart to finish."
    else
        echo "NVDriver installed. Restart to finish. Enjoy your NVIDIA GPU!!!"
    fi
}

if (( $# > 0 )); then
    [[ $# == 1 && "$1" = --uninstall ]] || fail "Usage: bash NVDriver.command [--uninstall]"
    uninstall=1
fi
[[ "$HOSTTYPE" = x86_64 && "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" != 1 ]] ||
    fail "Bad CPU type in executable"
script_dir=$PWD
if [[ "$0" = */* ]]; then
    script_dir=$(cd -P -- "${0%/*}/" && pwd -P)
fi
recovery=0
if [[ -d /System/Installation/CDIS ]]; then
    recovery=1
elif (( EUID != 0 )); then
    exec /usr/bin/sudo /bin/bash "$script_dir/${0##*/}" "$@"
fi
temp_dir=$(mktemp -d /private/tmp/nvdriver.XXXXXXXX)
info="$temp_dir/volume.plist"
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
select_target
if (( ! uninstall )); then choose_driver; fi
mount_target
prepare_target
apply_driver
