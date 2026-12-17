# Andor camera CLI

Command-line acquisition for an **Andor Zyla 4.2** using Andor SDK3.
Install the SDK using the instructions below, then run `capture.py` from the
repository root.

## Capturing

Run `python capture.py EXPOSURE GAIN INTERVAL [options]`. Exposure and interval
are integer milliseconds. Interval must be at least 250 ms. Exposure must fit
within the configured bounds (default 1 through 80% of interval, capped at
2,000,000 ms). **Without a frame or duration limit runs continue
until interrupted.** Ctrl+C and SIGTERM request a stop after the pending frame.

```bash
source .venv/bin/activate
python capture.py --list
python capture.py 10 keep 1000 --serial VSC-05869 --frames 5
python capture.py 10 keep 500 --serial VSC-05869 --auto --target 1500 --sat-limit 3800 --duration 30
python capture.py --header-guide
```

For unattended runs, replace `VSC-05869` with the exact serial shown by
`--list` for your camera. If that serial is unavailable, capture exits
with an error and saves no frames. Use `--camera N` for selection by SDK
index instead. Omitting both options selects index 0, which can be a simulator.

Gain accepts a zero-based
index from that camera's `--list` output, an exact quoted mode name or `keep`
for the current setting. Use `keep` on simulators.

- `--mode auto` uses continuous capture at 250, 500 or 1000 ms for fixed
  exposures. Explicit `continuous` requires those intervals and a
  writable SDK frame rate. `scheduled` spaces single-frame start commands.
  Processing can extend that interval.
- `--auto` uses scheduled acquisition because continuous exposure latency
  is unverified. Combining it with explicit continuous mode raises an error.
  The controller samples every seventh row and column, targets the median
  (`--target 30000`) and limits P99 (`--sat-limit 60000`). Set both below
  4095 for 12-bit output or 2047 for 11-bit output.
  The controller uses the camera's exposure readback and can adjust by
  fractions of a millisecond. The effective range is the overlap between
  the camera limits and `--min-exposure` through `--max-exposure`.
  The initial exposure must fall within that range.
- `--frames N` and `--duration S` stop at the first limit reached.
  Only frames received before the duration deadline are saved. Writing
  the last frame and stopping the camera can finish after the deadline.
  `--reserve-gb` keeps a disk reserve (default 5 decimal GB).
- `--cooler C` requires a cooling switch and either a writable Celsius
  target or an exact match among the camera's temperature presets.
  Capture starts without a cooling wait. Prior settings are restored on exit.
- `--output` defaults to `data`. Each run creates a UTC timestamp directory
  containing `frame_000001.fits` onwards and `capture.log`. Use `--log PATH`
  to redirect the text log. The Andor FITS schema and directory layout are
  retained. No Aurora CSV is generated.

Each FITS image stores unsigned counts with `BITPIX=16`. The integer
`BITDEPTH` records the SDK's camera bit depth. When unavailable, it defaults
to 12 for Mono12 and Mono12Packed or 16 for Mono16. `PIXFMT` records the
encoding, `INTERVAL` the requested cadence in seconds, and `CCD-TEMP` the
sensor temperature in Celsius when available.

When the SDK supports hardware timestamps, `CAMTICKS` records exposure
start in camera ticks and `TICKFREQ` gives ticks per second. During continuous
capture, the log warns if timestamps fail to advance or the gap exceeds
1.5 times the requested interval. This can indicate a missed frame.
Without hardware timestamps, sequential file numbers alone cannot detect gaps.
Run `--header-guide` for field definitions and
`python show.py path/to/frame_000001.fits` to view a frame.

## Automatic recovery

Recording and live view automatically retry SDK communication failures
(`AT_ERR_COMM`) and buffer timeouts (`AT_ERR_TIMEDOUT`) during capture.
No extra flags are needed. The first retry restarts acquisition after
1 second. If that fails, the next two retries reopen the camera after
2 and 5 seconds respectively. Reopening uses the original serial even if
you initially selected an index. It reapplies the current exposure, gain
when available, and requested cooling settings.

Each successful frame resets the retry count. Recovery keeps the same
preview window or recording directory, frame numbering and duration
deadline. Missed exposures leave a gap in time. Check the log for
interruptions, retry attempts and successful recovery.

If all three retries fail, capture exits with an error. Initial camera
selection, invalid settings and storage failures still fail immediately.
An SDK call that never returns or a process crash requires an external
restart, such as the hourly cron job below.

## Nightly capture with cron

The [example user crontab](nightly.crontab) starts a fresh capture every
hour from 16:00 through 07:00 local time. The last run finishes before
08:00. Each run captures for 59 minutes and 30 seconds, leaving about
30 seconds for setup and cleanup. If capture crashes, cron tries again
at the next scheduled hour. Each run gets its own UTC output directory.

Each hourly run starts at 100 ms and uses `--auto` to adjust exposure
between frames, aiming for five seconds between exposure starts. The
maximum exposure is 4000 ms or the camera limit, whichever is lower.
The job selects the Zyla's `16-bit (low noise & high well capacity)` gain
by name. Keep the quotes around the gain in the cron command.

At 2048 × 2048, the example's five-second cadence uses about 96 GB per
night. Allow for the 5 GB reserve and plan storage for successive nights.
The job never deletes earlier captures.

1. On the camera computer, use the account that can run `capture.py`.
   Verify that cron is running and both `/usr/bin/flock` and GNU
   `/usr/bin/timeout` are installed.
2. Check the project path, camera serial, exposure, gain, interval and
   output location in `nightly.crontab`. Try the command after the five
   schedule fields in a terminal with `--duration 15` for a short test.
3. Run `crontab -e` and add the adjusted job as **one line**, replacing
   any previous nightly capture entry. Keep unrelated jobs intact.
   Run `crontab -l` to check the installed schedule.

The job uses the project virtual environment directly. It skips a second
launch while the first holds the lock. If a process stalls, `timeout`
requests a graceful stop after 59 minutes and 40 seconds and forces it
to exit 10 seconds later if necessary. Close live view before the scheduled
start and leave the computer awake. Check `data/cron-YYYY-MM-DD.log` for
startup errors and the usual UTC run directories for FITS files.

## Live view for focusing

From a graphical desktop, install the optional OpenCV package in the same
virtual environment and add `--live` to your capture command.

```bash
python -m pip install opencv-python
python capture.py 100 keep 250 --serial VSC-05869 --live
```

Replace the serial with yours from `--list`. Click a star and press `+` to
zoom in. Adjust the lens until the star looks smallest. Press `H` to check
for clipping. If the core is red, try a shorter exposure. Press `Q` to
release the camera, then repeat the command without `--live` to record.

| Control | Action |
|---|---|
| Left click | Select the zoom center, or recenter while zoomed |
| `+` / `-` | Zoom from 1× to 16× in powers of two |
| `1` | Reset to the full frame and clear the selection |
| `A` | Switch between automatic contrast and the full camera range |
| `H` | Highlight pixels at the camera's digital maximum in red |
| `I` | Toggle exposure, frame rate, bit depth, temperature when available, zoom, peak ADU and selection marker |
| Space | Freeze or resume the display |
| `Q`, Esc or close window | Exit live view |

Automatic contrast maps the visible region's 1st and 99.9th percentiles
to black and white. Zoom, contrast and highlighting affect only the preview.
The camera keeps acquiring while the display is frozen. The usual cadence,
`--auto`, `--frames`, `--duration` and cooling settings still apply.

Live view skips disk reserve checks and creates no run directory or FITS
files. Logging goes to the terminal unless you also specify `--log PATH`.
Recording and `--list` work without OpenCV.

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

Run the acquisition and FITS tests without camera hardware using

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
