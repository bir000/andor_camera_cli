#!/usr/bin/env python3
"""Minimal SDK3 capture example: raw camera counts in 16-bit FITS files."""

import argparse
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


def main():
    invoked = utc_now()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='list cameras and gain modes')
    parser.add_argument('--camera', type=int, default=0, help='SDK camera index (default: 0)')
    parser.add_argument('--exposure-ms', type=float, default=10)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--interval-ms', type=float, default=0,
                        help='minimum start-to-start interval; acquisition and saving may take longer')
    parser.add_argument('--gain', help='exact SimplePreAmpGainControl mode from --list')
    parser.add_argument('--output', type=Path, default=Path('captures'))
    args = parser.parse_args()

    from pyAndorSDK3 import AndorSDK3
    sdk = AndorSDK3()
    if args.list:
        for index in range(sdk.DeviceCount):
            with sdk.GetCamera(index) as cam:
                print(f'{index}: {cam.CameraModel}, serial={cam.SerialNumber}')
                try:
                    print('  gain modes:', cam.available_options_SimplePreAmpGainControl)
                except AttributeError:
                    print('  gain control unavailable')
        return

    with sdk.GetCamera(args.camera) as cam:
        cam.TriggerMode = 'Internal'
        cam.CycleMode = 'Fixed'
        cam.FrameCount = 1
        if args.gain is not None:
            cam.SimplePreAmpGainControl = args.gain
        encodings = cam.available_options_PixelEncoding
        cam.PixelEncoding = next((e for e in ('Mono16', 'Mono12') if e in encodings),
                                 cam.PixelEncoding)
        if cam.PixelEncoding not in ('Mono16', 'Mono12', 'Mono12Packed'):
            raise ValueError('camera has no supported 12/16-bit pixel encoding')
        cam.ExposureTime = args.exposure_ms / 1000
        try:
            gain = cam.SimplePreAmpGainControl
        except AttributeError:
            gain = 'unavailable'
        metadata = {
            'INSTRUME': cam.CameraModel,
            'SERIAL': str(cam.SerialNumber),
            'EXPTIME': (float(cam.ExposureTime), 'Configured exposure in seconds'),
            'GAINMODE': gain,
        }
        args.output.mkdir(parents=True, exist_ok=True)
        directory = args.output / invoked.replace(':', '-').replace('+00-00', 'Z')
        directory.mkdir()  # Never reuse a run directory.
        print(f'Output: {directory}', flush=True)
        previous_start = None
        timeout_ms = math.ceil(cam.ExposureTime * 1000 + 10000)
        for frame in range(1, args.count + 1):
            if previous_start is not None:
                time.sleep(max(0, previous_start + args.interval_ms / 1000 - time.monotonic()))
            try:
                cam.queue_buffer(cam.ImageSizeBytes)
                started = time.monotonic()
                cam.AcquisitionStart()
                acquisition = cam.wait_buffer(timeout_ms)
                received_utc = utc_now()
                pixels = acquisition.image.copy()
            finally:
                try:
                    cam.AcquisitionStop()
                finally:
                    cam.flush()
            frame_metadata = {
                **metadata,
                'FRAMENO': frame,
                'DATE-RCV': (received_utc.removesuffix('+00:00'), 'Host receipt time UTC'),
            }
            previous_start = started
            path = directory / f'frame_{frame:06d}.fits'
            write_fits(path, pixels, frame_metadata)
            print(f'Saved {frame}/{args.count}: {path.name}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted; completed images are retained.', file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
