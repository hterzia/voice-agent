# Cloud Mobile Stratus C7 — Recovery & Rooting Guide

**Phone:** Cloud Mobile Stratus C7 (W18, MT6761 Helio A22, Android 12 Go, A/B partitions)
**Serial:** C7V240501004978

## Stock Firmware Location

All stock partition files are downloaded at: `/tmp/stock_fw/`

**Source:** `http://dracolusus.com/xda-developers/devices/cloud-mobile/stratus-c7/stock-firmware/mtkclient-dump/cloud-mobile-stratus-c7-stock-partitions-dump-android-12-go-W18_Stratus_C7_V4.0_20230428_1510/`

If `/tmp/stock_fw/` is gone (server reboot), re-download with:
```bash
BASE="http://dracolusus.com/xda-developers/devices/cloud-mobile/stratus-c7/stock-firmware/mtkclient-dump/cloud-mobile-stratus-c7-stock-partitions-dump-android-12-go-W18_Stratus_C7_V4.0_20230428_1510"
mkdir -p /tmp/stock_fw
for f in boot_a.bin boot_b.bin boot_para.bin dtbo_a.bin dtbo_b.bin expdb.bin flashinfo.bin frp.bin gpt.bin gpt_backup.bin gz_a.bin gz_b.bin lk_a.bin lk_b.bin logo.bin md1img_a.bin md1img_b.bin md_udc.bin metadata.bin nvcfg.bin nvdata.bin nvram.bin otp.bin para.bin persist.bin proinfo.bin protect1.bin protect2.bin scp_a.bin scp_b.bin sec1.bin seccfg.bin spmfw_a.bin spmfw_b.bin sspm_a.bin sspm_b.bin super.bin tee_a.bin tee_b.bin vbmeta_a.bin vbmeta_b.bin vbmeta_system_a.bin vbmeta_system_b.bin vbmeta_vendor_a.bin vbmeta_vendor_b.bin vendor_boot_a.bin vendor_boot_b.bin; do
    wget -q "$BASE/$f" -O "/tmp/stock_fw/$f"
    echo "Downloaded $f ($(stat -c%s /tmp/stock_fw/$f) bytes)"
done
```

## Full Recovery Process (tested and working)

### Prerequisites
- ADB and fastboot installed: `sudo apt install adb fastboot`
- USB cable connected
- Phone in fastboot mode (hold Volume Up during boot → select Fastboot)

### Step 1: Flash all physical partitions from fastboot

```bash
for part in boot_a boot_b vbmeta_a vbmeta_b vbmeta_system_a vbmeta_system_b vbmeta_vendor_a vbmeta_vendor_b vendor_boot_a vendor_boot_b dtbo_a dtbo_b lk_a lk_b tee_a tee_b spmfw_a spmfw_b sspm_a sspm_b scp_a scp_b gz_a gz_b md1img_a md1img_b; do
    sudo fastboot flash "$part" "/tmp/stock_fw/${part}.bin"
done
```

### Step 2: Enter fastbootd for dynamic partitions

```bash
sudo fastboot set_active b
sudo fastboot reboot fastboot
# Wait for fastbootd screen to appear (shows menu with options)
```

### Step 3: Flash super partition (contains system + vendor + product)

```bash
sudo fastboot flash super /tmp/stock_fw/super.bin
```
This takes ~2 minutes (2.5GB).

### Step 4: Erase data and reboot

```bash
sudo fastboot erase userdata
sudo fastboot erase metadata
sudo fastboot set_active b
sudo fastboot reboot
```

### Step 5: First boot

- Phone shows "orange state" warning about unlocked bootloader — this is NORMAL
- If stuck on orange screen, hold power 15 seconds to force restart
- First boot takes 2-3 minutes
- Go through Android setup wizard

## How to Properly Root (for next attempt)

Based on research from Nokia 2.2 (same MT6761 chip) and XDA forums:

### Step 1: Backup ALL partitions first

```bash
# Power off phone, use adb reboot edl from Android to enter preloader
adb reboot edl

# mtkclient dumps all partitions
cd /tmp/mtkclient
sudo /tmp/mtk-venv/bin/python mtk.py rl /tmp/full_backup/
```

### Step 2: Extract boot image

```bash
sudo /tmp/mtk-venv/bin/python mtk.py r boot_b /tmp/boot_b_original.img
```

### Step 3: Patch with Magisk

1. Install Magisk APK: `adb install /tmp/Magisk.apk`
2. Push boot image: `adb push /tmp/boot_b_original.img /sdcard/Download/`
3. Open Magisk → Install → Select and Patch a File → select boot_b_original.img
4. Pull patched image: `adb pull /sdcard/Download/magisk_patched*.img /tmp/`

### Step 4: Flash ONLY the patched boot — DO NOT TOUCH VBMETA

```bash
adb reboot bootloader
sudo fastboot flash boot_b /tmp/magisk_patched*.img
sudo fastboot reboot
```

**CRITICAL: Do NOT flash any vbmeta partition. Do NOT use --disable-verity or --disable-verification. Just flash the patched boot and nothing else.**

### Step 5: Verify root

```bash
adb shell su -c id
# Should show: uid=0(root)
```

### If root boot-loops

Recover immediately by flashing original boot:
```bash
# Enter fastboot (Volume Up during boot → Fastboot)
sudo fastboot flash boot_b /tmp/stock_fw/boot_b.bin
sudo fastboot reboot
```

## What NOT to Do

1. **NEVER flash a fabricated/empty vbmeta** — this is what bricked us
2. **NEVER use `--disable-verity --disable-verification`** on this phone
3. **NEVER use `fastboot erase userdata`** without `fastboot format` — use the full recovery process instead
4. **NEVER delete logical partitions** (system, vendor, product) from super
5. **Always backup ALL partitions** before any modification

## Key Phone Details

| Detail | Value |
|--------|-------|
| Model | Cloud Mobile Stratus C7 (codename W18) |
| Chipset | MediaTek MT6761 (Helio A22) |
| Android | 12 Go Edition |
| SDK | 31 |
| Partitions | A/B (active slot: b) |
| Bootloader | Unlocked |
| USB IDs | 0e8d:2008 (charging), 0e8d:201c (ADB), 0e8d:200e (preloader) |
| Stock build | W18_Stratus_C7_V4.0_20230428_1510 (firmware) / v220 (on device) |

## Tools Installed on Server

- ADB/fastboot: `sudo apt install adb fastboot`
- mtkclient: `/tmp/mtkclient/` with venv at `/tmp/mtk-venv/`
- Magisk APK: `/tmp/Magisk.apk` (v28.1)
- scrcpy 3.1: `/tmp/scrcpy-linux-x86_64-v3.1/scrcpy`
- f2fs-tools: `sudo apt install f2fs-tools`
- megatools: `sudo apt install megatools`
