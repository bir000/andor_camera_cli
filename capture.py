#!/usr/bin/env python3
"""Record Andor SDK3 frames as 16-bit FITS files or preview them for focusing."""

import argparse
from contextlib import contextmanager, ExitStack
from copy import copy
import logging
import re
import shutil
import signal
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import time

import numpy as np
from astropy.io import fits


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def write_fits(path, pixels, metadata):
    """Write linear camera counts, without scaling or gamma correction."""
    if pixels.ndim != 2 or pixels.dtype != np.dtype('uint16'):
        raise ValueError("expected a two-dimensional uint16 image")
    header = fits.Header()
    header.update(metadata)
    header['BUNIT'] = 'adu'
    temporary = path.with_suffix('.fits.part')
    try:
        with temporary.open('wb') as output:
            fits.PrimaryHDU(pixels, header=header).writeto(output)
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


GUIDE = """Andor SDK3 FITS guide
One unsigned 16-bit image per file (BUNIT adu, BSCALE 1, BZERO 32768).
INSTRUME and SERIAL identify the camera. GAINMODE is the SDK mode.
BITDEPTH is the camera bit depth, inferred from pixel encoding if unavailable.
BITPIX is always 16 for FITS storage.
PIXFMT records the SDK pixel encoding. INTERVAL is requested cadence in seconds.
CCD-TEMP gives sensor temperature in Celsius when available.
CAMTICKS and TICKFREQ give hardware exposure start ticks and ticks per second
when supported. The camera clock has no assumed UTC origin.
EXPTIME is configured exposure in seconds read back from the SDK.
FRAMENO is the one-based run counter. DATE-RCV is host UTC immediately
after retrieval, not a measured exposure timestamp.
ACQMODE records scheduled or continuous capture. AUTOEXP records host control.
"""


def arguments(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        usage='%(prog)s EXPOSURE GAIN INTERVAL [options] | %(prog)s --list | %(prog)s --header-guide')
    p.add_argument('exposure', nargs='?', type=int, help='initial exposure in ms')
    p.add_argument('gain', nargs='?', help='Andor index, mode name or keep')
    p.add_argument('interval', nargs='?', type=int, help='cadence in ms (>=250)')
    p.add_argument('--auto', action='store_true', help='adjust exposure between scheduled frames')
    p.add_argument('--target', type=int, default=30000, help='median target in ADU (30000)')
    p.add_argument('--sat-limit', type=int, default=60000, help='P99 ceiling in ADU (60000)')
    p.add_argument('--min-exposure', type=int, default=1, help='minimum ms (1)')
    p.add_argument('--max-exposure', type=int, help='maximum ms (80%% of interval)')
    p.add_argument('--live', action='store_true', help='OpenCV focusing preview without recording (Q or Esc to exit)')
    p.add_argument('--frames', type=int, help='frame limit, including acquisitions while preview is frozen')
    p.add_argument('--duration', type=float, help='seconds excluding setup')
    p.add_argument('--output', type=Path, default=Path('data'), help='parent directory (default data)')
    p.add_argument('--log', type=Path, help='text log path')
    p.add_argument('--cooler', type=int, help='target Celsius on supported cameras')
    p.add_argument('--reserve-gb', type=float, default=5, help='free decimal GB (5)')
    p.add_argument('--mode', choices=['auto', 'continuous', 'scheduled'], default='auto',
                   help='auto selects continuous for fixed exposures at 250/500/1000 ms')
    p.add_argument('--header-guide', action='store_true', help='show FITS guide and exit')
    p.add_argument('--list', action='store_true', help='list cameras and gain modes')
    device = p.add_mutually_exclusive_group()
    device.add_argument('--camera', type=int, default=0, help='SDK device index (default 0)')
    device.add_argument('--serial', help='exact camera serial from --list')
    a = p.parse_args(argv)
    if a.serial is not None and not a.serial.strip():
        p.error('--serial must be nonempty')
    if a.header_guide:
        p.print_help()
        print(GUIDE)
        p.exit()
    if a.list:
        return a
    if a.interval is None:
        p.error('capture requires EXPOSURE GAIN INTERVAL')
    if a.interval < 250:
        p.error('interval must be at least 250 ms')
    if a.gain.startswith('-') and a.gain[1:].isdigit():
        p.error('gain index must be nonnegative')
    cap = min(2000000, a.interval * 8 // 10)
    if a.max_exposure is None:
        a.max_exposure = cap
    if not 1 <= a.min_exposure <= a.exposure <= a.max_exposure <= cap:
        p.error(f'require 1 <= min-exposure <= exposure <= max-exposure <= {cap} ms')
    if not 0 < a.target < a.sat_limit < 65532:
        p.error('require 0 < target < sat-limit < 65532')
    if a.frames is not None and a.frames < 1:
        p.error('--frames must be positive')
    if a.duration is not None and not (0 < a.duration < math.inf):
        p.error('--duration must be finite and positive')
    if not 0 <= a.reserve_gb < math.inf or a.camera < 0:
        p.error('invalid disk reserve or camera index')
    if a.mode == 'continuous' and (a.auto or a.interval not in (250, 500, 1000)):
        p.error('Andor continuous requires fixed exposure and 250, 500 or 1000 ms')
    if a.mode == 'auto':
        use_stream = not a.auto and a.interval in (250, 500, 1000)
        a.mode = 'continuous' if use_stream else 'scheduled'
    return a


def adjust(a, pixels, current, ceiling):
    median, p99 = np.percentile(pixels[::7, ::7], [50, 99])
    factor = 1 if abs(median - a.target) <= .1 * a.target else a.target / max(median, 1)
    factor = min(factor, a.sat_limit / max(p99, 1))
    if np.count_nonzero(pixels >= ceiling) >= .01 * pixels.size:
        factor = min(factor, .75)
    proposed = current * max(.5, min(1.25, factor))
    return max(a.min_exposure, min(a.max_exposure, proposed))


@contextmanager
def cooling(cam, target):
    with ExitStack() as restore:
        if target is not None:
            try:
                enabled = cam.SensorCooling
                options = getattr(cam, 'available_options_TemperatureControl', [])
                feature = 'TemperatureControl' if options else 'TargetSensorTemperature'
                original = getattr(cam, feature)
            except AttributeError as exc:
                raise ValueError('camera lacks adjustable cooler control') from exc
            setting = float(target)
            if options:
                for option in options:
                    match = re.fullmatch(r'\s*([+-]?\d+(?:\.\d+)?)\s*(?:°?\s*C)?\s*', option, re.I)
                    if match and float(match[1]) == target:
                        setting = option
                        break
                else:
                    raise ValueError(f'unsupported cooler target {target} C, choose from {options}')
            restore.callback(setattr, cam, 'SensorCooling', enabled)
            cam.SensorCooling = True
            restore.callback(setattr, cam, feature, original)
            setattr(cam, feature, setting)
        yield


@contextmanager
def acquiring(cam, buffers, frame_number=1):
    phase = 'queue'
    try:
        for _ in range(buffers):
            cam.queue_buffer(cam.ImageSizeBytes)
        phase = 'start'
        start_time = time.monotonic()
        cam.AcquisitionStart()
        phase = 'acquire'
        yield start_time
        phase = 'stop'
        cam.AcquisitionStop()
    except BaseException as error:
        if phase == 'start':
            logging.error('AcquisitionStart failed at frame %d: %s', frame_number, error)
        # A failed command may have reached the camera before communication
        # broke. Check its state before issuing another command.
        try:
            if phase == 'acquire' or (phase == 'start' and getattr(cam, 'CameraAcquiring', False)):
                cam.AcquisitionStop()
        except Exception as exc:
            logging.warning('Camera stop cleanup also failed: %s', exc)
        try:
            cam.flush()
        except Exception as exc:
            logging.warning('Buffer cleanup also failed: %s', exc)
        raise
    else:
        cam.flush()


def optional_feature(cam, name):
    """Some SDK features exist but cannot be read during acquisition."""
    try:
        return getattr(cam, name, None)
    except Exception as exc:
        if getattr(exc, 'err_code', None) in (2, 4):  # NOTIMPLEMENTED, NOTREADABLE
            return None
        raise


def bit_depth(cam):
    """SDK3 reports e.g. '11 Bit' even when the transport uses Mono12."""
    reported = str(optional_feature(cam, 'BitDepth')).strip()
    match = re.fullmatch(r'(\d+)(?:\s*-?\s*bits?)?', reported, re.I)
    if match and 1 <= int(match[1]) <= 16:
        return int(match[1])
    return {'Mono16': 16, 'Mono12': 12, 'Mono12Packed': 12}[cam.PixelEncoding]


def configure(cam, a):
    cam.TriggerMode = 'Internal'
    cam.CycleMode = 'Continuous' if a.mode == 'continuous' else 'Fixed'
    if a.mode == 'scheduled':
        cam.FrameCount = 1
    if a.gain not in (None, 'keep'):
        modes = list(getattr(cam, 'available_options_SimplePreAmpGainControl', []))
        gain = a.gain
        if gain.isdecimal() and int(gain) < len(modes):
            gain = modes[int(gain)]
        if gain not in modes:
            raise ValueError('unknown Andor gain, use --list or keep')
        cam.SimplePreAmpGainControl = gain
    encodings = cam.available_options_PixelEncoding
    encoding = next((e for e in ('Mono16', 'Mono12', 'Mono12Packed') if e in encodings), None)
    if not encoding:
        raise ValueError('camera has no supported 12/16-bit pixel encoding')
    cam.PixelEncoding = encoding
    depth = bit_depth(cam)
    if a.auto and a.sat_limit >= (1 << depth) - 1:
        raise ValueError(f'{depth}-bit auto requires --target and --sat-limit below {(1 << depth) - 1}')
    a.min_exposure = max(a.min_exposure, cam.min_ExposureTime * 1000)
    a.max_exposure = min(a.max_exposure, cam.max_ExposureTime * 1000)
    if a.min_exposure > a.max_exposure:
        raise ValueError('configured exposure range does not overlap camera limits')
    if not a.min_exposure <= a.exposure <= a.max_exposure:
        raise ValueError(f'initial exposure must be within {a.min_exposure:g}-{a.max_exposure:g} ms')
    logging.info('Effective exposure range %g-%g ms', a.min_exposure, a.max_exposure)
    cam.ExposureTime = a.exposure / 1000
    if a.mode == 'continuous':
        fps = 1000 / a.interval
        cam.FrameRate = fps
        if not math.isclose(cam.FrameRate, fps, rel_tol=.001):
            raise ValueError('camera could not set requested continuous rate')


def wait_for_frame(cam, timeout_ms, deadline, poll=None):
    """Only preview splits a long SDK wait to service the window event loop."""
    end = min(deadline, time.monotonic() + timeout_ms / 1000)
    while True:
        remaining = end - time.monotonic()
        if remaining <= 0:
            return None
        partial = poll is not None and remaining > 0.05
        try:
            frame = cam.wait_buffer(50 if partial else math.ceil(remaining * 1000))
        except Exception as exc:
            # SDK3 CameraException.err_code is the IntEnum AT_ERR_TIMEDOUT (13).
            if not isinstance(exc, TimeoutError) and getattr(exc, 'err_code', None) != 13:
                raise
            if partial and not poll():
                return None
            if partial and time.monotonic() < end:
                continue
            if end == deadline and time.monotonic() >= deadline:
                return None
            raise
        return frame if time.monotonic() < deadline else None


@contextmanager
def camera_timestamps(cam):
    """Enable timestamp metadata before allocating buffers, then restore settings."""
    frequency = optional_feature(cam, 'TimestampClockFrequency')
    if not frequency:
        yield None
        return
    with ExitStack() as restore:
        try:
            for feature in ('MetadataEnable', 'MetadataTimestamp'):
                if not getattr(cam, feature):
                    setattr(cam, feature, True)
                    restore.callback(setattr, cam, feature, False)
            # SDK3's Metadata constructor also requires a readable MetadataFrameInfo.
            getattr(cam, 'MetadataFrameInfo')
        except Exception as exc:
            # Unsupported, read-only or unavailable features are optional.
            if not isinstance(exc, AttributeError) and getattr(exc, 'err_code', None) not in (2, 3, 4, 5):
                raise
            restore.close()
            logging.warning('Camera timestamps unavailable: %s', exc)
            frequency = None
        yield frequency


RETRY_DELAYS = (1, 2, 5)


class CameraUnavailable(ValueError):
    """The requested serial is absent or busy during device discovery."""


@contextmanager
def camera_session(sdk, settings):
    with selected_camera(sdk, settings) as cam:
        configure(cam, settings)
        with cooling(cam, settings.cooler), camera_timestamps(cam) as frequency:
            metadata = dict(INSTRUME=cam.CameraModel, SERIAL=str(cam.SerialNumber),
                            BITDEPTH=(bit_depth(cam), 'Camera bits per pixel'),
                            PIXFMT=cam.PixelEncoding,
                            INTERVAL=(settings.interval / 1000, 'Requested cadence in seconds'),
                            GAINMODE=getattr(cam, 'SimplePreAmpGainControl', 'unavailable'),
                            ACQMODE=settings.mode, AUTOEXP=settings.auto)
            yield cam, frequency, metadata, cam.ImageSizeBytes


def close_for_recovery(stack):
    """A disconnected camera may also fail to stop, flush or restore settings."""
    try:
        stack.close()
    except Exception as exc:
        logging.warning('Camera cleanup during recovery failed: %s', exc)


def read_frame(cam, settings, stream, number, restart, frequency, deadline, poll):
    continuous = settings.mode == 'continuous'
    next_due = None
    with ExitStack() as single:
        if continuous:
            if restart:
                stream.enter_context(acquiring(cam, 4, number))
        else:
            if number > 1 and settings.auto:
                cam.ExposureTime = settings.exposure / 1000
            started = single.enter_context(acquiring(cam, 1, number))
            next_due = started + settings.interval / 1000
        actual = float(cam.ExposureTime)
        timeout_ms = math.ceil(actual * 1000 + (settings.interval if continuous else 0) + 10000)
        acq = wait_for_frame(cam, timeout_ms, deadline, poll)
        if acq is None:
            return None
        received = utc_now().removesuffix('+00:00')
        pixels = acq.image.copy()
        ticks = acq.metadata.timestamp if frequency else None
        if continuous:
            cam.queue_buffer(cam.ImageSizeBytes)
    return pixels, actual, received, ticks, optional_feature(cam, 'SensorTemperature'), next_due


def capture(sdk, a, directory, stop):
    # Run state outlives both the acquisition buffers and the camera handle.
    settings = copy(a)
    continuous = a.mode == 'continuous'
    count = retries = 0
    previous_ticks = None
    with ExitStack() as run, ExitStack() as device, ExitStack() as stream:
        preview = None
        if a.live:
            from preview import LiveView
            preview = run.enter_context(LiveView())
        poll = preview.poll if preview else None
        cam, frequency, metadata, image_size = device.enter_context(camera_session(sdk, settings))
        # Pin the observed identity and gain rather than relying on SDK index order.
        settings.serial = metadata['SERIAL']
        if metadata['GAINMODE'] != 'unavailable':
            settings.gain = metadata['GAINMODE']
        due = time.monotonic()
        deadline = due + (a.duration or math.inf)
        while not stop.is_set() and (a.frames is None or count < a.frames):
            if not continuous:
                stop.wait(max(0, min(due, deadline) - time.monotonic()), poll)
            if stop.is_set() or time.monotonic() >= deadline:
                break
            if not preview:
                free = shutil.disk_usage(directory).free
                if free < a.reserve_gb * 1e9 + 2 * image_size + 16384:
                    raise RuntimeError('disk reserve reached')
            try:
                if cam is None:
                    cam, frequency, metadata, image_size = device.enter_context(camera_session(sdk, settings))
                    if stop.is_set() or time.monotonic() >= deadline:
                        break
                result = read_frame(cam, settings, stream, count + 1, count == 0 or retries > 0,
                                    frequency, deadline, poll)
            except Exception as exc:
                # SDK3 AT_ERR_TIMEDOUT / AT_ERR_COMM. Only camera operations are retried.
                transient = (isinstance(exc, (TimeoutError, CameraUnavailable))
                             or getattr(exc, 'err_code', None) in (13, 17))
                if not transient:
                    raise
                if retries == len(RETRY_DELAYS):
                    logging.error('Camera recovery exhausted after %d attempts at frame %d: %s',
                                  retries, count + 1, exc)
                    raise
                delay = RETRY_DELAYS[retries]
                retries += 1
                logging.warning('Frame %d interrupted: %s. Recovery %d/%d in %ds: %s',
                                count + 1, exc, retries, len(RETRY_DELAYS), delay,
                                'restart acquisition' if retries == 1 else f'reopen {settings.serial}')
                close_for_recovery(stream)
                previous_ticks = None
                if retries > 1:
                    close_for_recovery(device)
                    cam = None
                stop.wait(max(0, min(delay, deadline - time.monotonic())), poll)
                continue
            if result is None:
                break
            pixels, actual, received, ticks, temperature, due = result
            count += 1
            if retries:
                logging.info('Camera %s recovered at frame %d after %d attempt(s)', settings.serial, count, retries)
                retries = 0
            if ticks is not None:
                metadata.update(CAMTICKS=ticks, TICKFREQ=frequency)
                if continuous and previous_ticks is not None:
                    gap_ms = (ticks - previous_ticks) * 1000 / frequency
                    if gap_ms <= 0 or gap_ms > 1.5 * a.interval:
                        logging.warning('Camera timestamp gap before frame %d: %g ms (expected %d ms)',
                                        count, gap_ms, a.interval)
                previous_ticks = ticks
            depth = metadata['BITDEPTH'][0]
            if preview:
                preview.show(pixels, actual, depth, temperature)
                if not preview.poll():
                    break
            else:
                frame = {**metadata, 'FRAMENO': count,
                         'EXPTIME': (actual, 'Configured exposure in seconds'),
                         'DATE-RCV': (received, 'Host receipt time UTC')}
                if temperature is not None and math.isfinite(temperature):
                    frame['CCD-TEMP'] = (temperature, 'Sensor temperature in Celsius')
                path = directory / f'frame_{count:06d}.fits'
                write_fits(path, pixels, frame)
                logging.info('Saved %s (%.6g ms)', path, actual * 1000)
            if a.auto:
                ceiling = min(65532, (1 << depth) - 1)
                settings.exposure = adjust(settings, pixels, actual * 1000, ceiling)


class StopRequest:
    """Signal handlers must not re-enter a lock held by the scheduled wait."""
    requested = False

    def request(self, signum, frame):
        self.requested = True

    def is_set(self):
        return self.requested

    def wait(self, seconds, poll=None):
        end = time.monotonic() + seconds
        while not self.requested:
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            if poll and not poll():
                self.requested = True
                break
            time.sleep(min(remaining, 0.05 if poll else 0.1))


@contextmanager
def selected_camera(sdk, a):
    """Keep the matching handle open so a reordered index cannot select another camera."""
    indices = range(sdk.DeviceCount) if a.serial is not None else (a.camera,)
    for index in indices:
        try:
            camera = sdk.GetCamera(index)
        except Exception as exc:
            if a.serial is None or getattr(exc, 'err_code', None) != 38:  # AT_ERR_DEVICEINUSE
                raise
            logging.warning('Skipping busy camera at index %d', index)
            continue
        with camera as cam:
            serial = str(cam.SerialNumber)
            if a.serial is not None and serial != a.serial:
                continue
            logging.info('Camera %d: %s, serial=%s', index, cam.CameraModel, serial)
            yield cam
            return
    raise CameraUnavailable(f'No available camera with serial {a.serial!r}. Check --list.')


def main():
    a = arguments()
    from pyAndorSDK3 import AndorSDK3
    sdk = AndorSDK3()
    if a.list:
        for index in range(sdk.DeviceCount):
            with sdk.GetCamera(index) as cam:
                print(f'{index}: {cam.CameraModel}, serial={cam.SerialNumber}')
                modes = getattr(cam, 'available_options_SimplePreAmpGainControl', [])
                print('  keep: retain current gain')
                for i, mode in enumerate(modes):
                    print(f'  {i}: {mode}')
        return

    directory = None
    handlers = [logging.StreamHandler()]
    if not a.live:
        directory = a.output / utc_now().replace(':', '-').replace('+00-00', 'Z')
        directory.mkdir(parents=True)
        handlers.append(logging.FileHandler(a.log or directory / 'capture.log'))
    elif a.log:
        handlers.append(logging.FileHandler(a.log))
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    stop = StopRequest()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop.request)
    logging.info('Output %s, mode %s', directory or 'live preview only', a.mode)
    try:
        capture(sdk, a, directory, stop)
    except Exception:
        logging.exception('Acquisition failed')
        sys.exit(1)


if __name__ == '__main__':
    main()
