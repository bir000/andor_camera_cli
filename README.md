# Andor camera CLI

Command-line acquisition for an **Andor Zyla 4.2** using Andor SDK3.
Install the SDK using the instructions below, then run `capture.py` from the
repository root.

Inputs:

- Gain mode
- Exposure time
- Number of exposures
- Time between exposures

Output:

- Images in a directory named with the command invocation timestamp
- One FITS image per frame with unsigned 16-bit camera counts and acquisition metadata

## Capture example

```bash
source .venv/bin/activate
python capture.py --list
python capture.py --camera 0 --exposure-ms 10 --count 5 --interval-ms 1000
```

Use the index printed by `--list`. Simulators are listed alongside physical
cameras. Add `--gain 'EXACT MODE FROM --list'` to select a gain mode on cameras
that support it; omit this option for the simulators. Without it, the current
camera gain is retained and recorded when available.

The example assumes sensible inputs: a valid camera index, positive exposure
and frame count, and a finite nonnegative interval. Camera settings are passed
directly to the SDK, which reports unsupported values.

Images are saved under `captures/<invocation-timestamp>/frame_000001.fits`, etc.
Use `--output PATH` to change the parent directory. The primary FITS header
records the camera model (`INSTRUME`), serial number (`SERIAL`), frame number
(`FRAMENO`), gain mode (`GAINMODE`) and configured exposure in seconds
(`EXPTIME`, read back from the SDK). `DATE-RCV` is the UTC time the host
received the frame. It does not measure the start of exposure.

This example uses sequential, single-frame internal acquisitions. `--interval-ms`
is a **minimum start-to-start interval**, not an idle gap: acquisition and disk
writes can make it longer. It is not a precision triggering or high-speed
streaming implementation. Timestamps come from the host, not the sensor.
Astropy preserves unsigned counts using FITS `BZERO=32768` and `BSCALE=1`.
To display a saved frame, run `python show.py path/to/frame_000001.fits`.

Ctrl+C stops acquisition and retains completed files. Failed runs return a
nonzero exit code. Images are written to temporary `.fits.part` files before
renaming them to `.fits`.

## Linux installation

Use the Andor Linux SDK appropriate for the camera and host architecture. The
paths below assume SDK **3.15.30175.0** is unpacked in this repository. Adjust the
paths if using another version.

Run the commands from a Bash terminal. System library installation requires
administrator access; Python packages are installed in a project virtual
environment without `sudo`.

### 1. Install prerequisites

Install Python 3 with pip and virtual environment support, the C++ runtime, and
libusb 1.0. For example, on Debian/Ubuntu:

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv libstdc++6 libusb-1.0-0
```

On Fedora:

```bash
sudo dnf install python3 python3-pip libstdc++ libusb1
```

### 2. Install the native SDK libraries

From the repository root:

```bash
cd andor-sdk3-3.15.30175.0/andor
sudo bash ./install_andor
cd ../..
```

At the installer prompts:

- Confirm installation.
- For a **USB3 camera**, decline the Bitflow installation. Camera Link setups
  require the appropriate frame-grabber drivers; use the bundled Bitflow
  instructions for a supported Bitflow card.
- Decline installation of the Python module. Install it in the virtual
  environment in the next step instead.

The installer places shared libraries in `/usr/local/lib`, installs USB device
permission rules, and updates the dynamic linker cache. Documentation and
examples are copied to `/opt/andor`.

The local installer has been patched to ignore Windows `:Zone.Identifier`
metadata files when selecting SDK libraries. If a freshly unpacked installer
fails with `cp: cannot stat ... :Zone.Identifier`, use the patched installer
for this SDK version.

### 3. Create the Python environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install numpy cffi astropy matplotlib
python -m pip install --no-build-isolation \
  ./andor-sdk3-3.15.30175.0/andor/Python/pyAndorSDK3
```

NumPy and CFFI support the camera wrapper. Astropy handles FITS files.
Matplotlib is only required for `show.py`.
Installing setuptools first provides compatibility for the vendor installer's
legacy `distutils` import. `--no-build-isolation` uses these installed build
dependencies.

Activate the environment with `source .venv/bin/activate` in each new Bash
session. This activation script does not work in Emacs Eshell. Activation is
optional: `.venv/bin/python` can be used in place of `python` in all commands.

### 4. Check SDK loading and device discovery

With the virtual environment active:

```bash
python - <<'PY'
from pyAndorSDK3 import AndorSDK3

sdk = AndorSDK3()
print("SDK:", sdk.SoftwareVersion)
print("Devices:", sdk.DeviceCount)
for index in range(sdk.DeviceCount):
    with sdk.GetCamera(index) as camera:
        print(index, camera.CameraModel, camera.SerialNumber)
PY
```

The SDK includes simulated cameras, so a nonzero device count does not by
itself confirm detection of the physical Zyla. Check the reported model and
serial number. Tests with SDK simulators (`SFT-1000` and `SFT-1001`) covered
cancellation and reacquisition. `capture.py` has also captured
images from the physical camera. Gain selection remains unverified because
the simulators expose no gain control.

Run the FITS writer tests with:

```bash
python -m unittest -v test_capture
```

### 5. Connect the physical camera

For USB3, reconnect the camera after installation so the USB permission rules
can take effect. If necessary, reload the rules first:

```bash
sudo udevadm control --reload-rules
```

For sustained USB acquisition, consult the bundled
[USB configuration instructions](andor-sdk3-3.15.30175.0/andor/doc/USBManualConfig.txt).
They describe increasing `usbfs_memory_mb` to 1000 MB for large transfers.
For Camera Link, follow the bundled
[Bitflow configuration instructions](andor-sdk3-3.15.30175.0/andor/doc/BitflowManualConfig.txt).

## SDK references

- [SDK3 manual](<andor-sdk3-3.15.30175.0/andor/doc/Andor Software Development Kit 3.pdf>)
- [Zyla feature reference](<andor-sdk3-3.15.30175.0/andor/doc/CameraFeatureReference/Zyla Feature Reference.pdf>)
- [Python wrapper documentation](andor-sdk3-3.15.30175.0/andor/Python/pyAndorSDK3/README.rst)
- [Python examples](andor-sdk3-3.15.30175.0/andor/Python/pyAndorSDK3/examples)
