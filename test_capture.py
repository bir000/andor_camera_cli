"""Run with: python -m unittest -v test_capture"""
from contextlib import ExitStack, nullcontext, contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from capture import (StopRequest, adjust, arguments, capture, cooling,
                     main, selected_camera, write_fits)
from preview import LiveView, crop_bounds, grayscale


class FitsTests(unittest.TestCase):
    def test_header_and_lossless_unsigned_pixels(self):
        pixels = np.array([[0, 255, 256], [4095, 32768, 65535]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.fits'
            metadata = {"EXPTIME": 0.01, "GAINMODE": "low", "FRAMENO": 1,
                        "DATE-RCV": "2026-12-16T11:22:33.123456"}
            write_fits(path, pixels, dict(metadata, EXPTIME=(0.01, "Seconds")))
            with fits.open(path, memmap=False) as hdus:
                hdus.verify("exception")
                for key, value in metadata.items():
                    self.assertEqual(hdus[0].header[key], value)
                self.assertEqual(hdus[0].header["BUNIT"], "adu")
                self.assertEqual(hdus[0].data.dtype, np.uint16)
                np.testing.assert_array_equal(hdus[0].data, pixels)
            self.assertFalse(path.with_suffix(".fits.part").exists())

    def test_rejects_data_that_would_lose_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.fits'
            with self.assertRaises(ValueError):
                write_fits(path, np.array([[65536]], dtype=np.uint32), {})
            self.assertFalse(path.exists())

    def test_partial_write_is_removed_on_failure(self):
        def fail_after_header(output):
            output.write(b'partial header')
            raise OSError('disk full')

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'image.fits'
            with patch.object(fits.PrimaryHDU, 'writeto', side_effect=fail_after_header):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    write_fits(path, np.zeros((2, 2), dtype=np.uint16), {})
            self.assertEqual(list(path.parent.iterdir()), [])


class CliTests(unittest.TestCase):
    def test_positional_defaults(self):
        a = arguments(['10', '0', '500'])
        self.assertEqual((a.mode, a.max_exposure, a.output), ('continuous', 400, Path('data')))
        self.assertIsNone(a.frames)
        self.assertEqual(arguments(['10', 'keep', '750']).mode, 'scheduled')

    def test_list_without_capture_settings(self):
        self.assertTrue(arguments(['--list']).list)

    def test_serial_rejects_blank_or_conflicting_selector(self):
        for options in (['--serial', ' '], ['--camera', '0', '--serial', 'TEST-1']):
            with self.subTest(options=options), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(['10', 'keep', '250', *options])

    def test_removed_options(self):
        for flag in ('--exposure-ms', '--gain', '--interval-ms', '--count'):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(['10', 'keep', '500', flag, '1'])

    def test_auto(self):
        a = arguments('10 keep 250 --auto --target 1500 --sat-limit 3800 --frames 2'.split())
        self.assertEqual(a.mode, 'scheduled')
        self.assertEqual(adjust(a, np.zeros((8, 8)), 10, 4095), 12.5)
        self.assertEqual(adjust(a, np.full((8, 8), 4095), 10, 4095), 5)

    def test_invalid_arguments(self):
        for cmd in ['', '10', '10 0', '10 0 249', '201 0 250', '10 -1 500', '10 keep 500 --duration nan',
                    '10 keep 500 --frames 0', '10 keep 500 --reserve-gb -1', '10 keep 500 --auto --mode continuous',
                    '10 keep 300 --mode continuous']:
            with self.subTest(cmd=cmd), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                arguments(cmd.split())

    def test_guide(self):
        with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit) as result:
            arguments(['--header-guide'])
        self.assertEqual(result.exception.code, 0)
        self.assertIn('EXPTIME', out.getvalue())
        self.assertIn('BITDEPTH', out.getvalue())

    def test_restore_cooling_on_failure(self):
        cam = SimpleNamespace(SensorCooling=False, TargetSensorTemperature=5)
        with self.assertRaises(RuntimeError), cooling(cam, -10):
            self.assertTrue(cam.SensorCooling)
            self.assertEqual(cam.TargetSensorTemperature, -10)
            raise RuntimeError()
        self.assertFalse(cam.SensorCooling)
        self.assertEqual(cam.TargetSensorTemperature, 5)

    def test_enumerated_cooling_uses_exact_supported_target_and_restores(self):
        cam = SimpleNamespace(SensorCooling=False, TemperatureControl='0°C',
                              available_options_TemperatureControl=['0°C', '-10.0 C'])
        with cooling(cam, -10):
            self.assertTrue(cam.SensorCooling)
            self.assertEqual(cam.TemperatureControl, '-10.0 C')
        with self.assertRaisesRegex(ValueError, 'unsupported cooler target'), cooling(cam, -8):
            self.fail('unsupported temperature accepted')
        self.assertEqual(cam.TemperatureControl, '0°C')
        self.assertFalse(cam.SensorCooling)


class CameraSelectionTests(unittest.TestCase):
    def setUp(self):
        self.devices = [SimpleNamespace(CameraModel='Simulator', SerialNumber='SFT-1000'),
                        SimpleNamespace(CameraModel='Zyla', SerialNumber='VSC-05869')]
        self.opened = []
        self.closed = []
        self.sdk = SimpleNamespace(DeviceCount=len(self.devices), GetCamera=self.open_camera)

    @contextmanager
    def open_camera(self, index):
        self.opened.append(index)
        try:
            yield self.devices[index]
        finally:
            self.closed.append(index)

    def test_match_keeps_verified_camera_open_and_closes_others(self):
        args = arguments('10 keep 250 --serial VSC-05869'.split())
        with selected_camera(self.sdk, args) as cam:
            self.assertIs(cam, self.devices[1])
            self.assertEqual(self.closed, [0])
        self.assertEqual(self.opened, [0, 1])
        self.assertEqual(self.closed, [0, 1])

    def test_missing_serial_never_falls_back_to_index(self):
        args = arguments('10 keep 250 --serial VSC-0586'.split())
        with self.assertRaisesRegex(ValueError, 'VSC-0586'), selected_camera(self.sdk, args):
            self.fail('partial serial matched')
        self.assertEqual(self.closed, [0, 1])

    def test_explicit_index_opens_only_requested_device(self):
        args = arguments('10 keep 250 --camera 1'.split())
        with selected_camera(self.sdk, args) as cam:
            self.assertIs(cam, self.devices[1])
        self.assertEqual(self.opened, [1])

    def test_busy_device_does_not_hide_target(self):
        error = RuntimeError('AT_ERR_DEVICEINUSE')
        error.err_code = 38
        args = arguments('10 keep 250 --serial VSC-05869'.split())
        with patch.object(self.sdk, 'GetCamera', side_effect=[error, self.open_camera(1)]), \
                self.assertLogs(level='WARNING'), selected_camera(self.sdk, args) as cam:
            self.assertIs(cam, self.devices[1])


class PreviewTests(unittest.TestCase):
    def test_stretch_preserves_raw_counts_and_maps_sensor_range(self):
        for depth in (12, 16):
            full = (1 << depth) - 1
            pixels = np.array([[0, full // 2, full]], dtype=np.uint16)
            original = pixels.copy()
            result = grayscale(pixels, depth, False)
            self.assertEqual(result.dtype, np.uint8)
            np.testing.assert_array_equal(result, [[0, 127, 255]])
            dark = np.array([[100, 110, 120]], dtype=np.uint16)
            self.assertEqual(grayscale(dark, depth, True).tolist()[0][::2], [0, 255])
            np.testing.assert_array_equal(dark, [[100, 110, 120]])
            np.testing.assert_array_equal(pixels, original)

    def test_stretch_flat_and_sparse_images(self):
        image = np.zeros((100, 100), dtype=np.uint16)
        np.testing.assert_array_equal(grayscale(image, 16, True), 0)
        image[0, 0] = 400
        stretched = grayscale(image, 16, True)
        self.assertEqual(stretched[0, 0], 255)
        self.assertEqual(np.count_nonzero(stretched), 1)

    def test_zoom_bounds_at_edges(self):
        self.assertEqual(crop_bounds((80, 120), None, 2), (30, 20, 60, 40))
        self.assertEqual(crop_bounds((80, 120), (0, 0), 4), (0, 0, 30, 20))
        self.assertEqual(crop_bounds((80, 120), (119, 79), 4), (90, 60, 30, 20))
        self.assertEqual(crop_bounds((8, 8), (7, 7), 16), (7, 7, 1, 1))

    def test_controls_operate_while_display_is_frozen(self):
        with patch.dict(sys.modules, cv2=SimpleNamespace(EVENT_LBUTTONDOWN=1,
                        getWindowProperty=lambda *args: 1, WND_PROP_VISIBLE=4)), \
                patch.dict('os.environ', DISPLAY=':0'), patch.object(LiveView, 'draw'):
            view = LiveView()
            first = np.zeros((200, 300), dtype=np.uint16)
            view.show(first, .01, 16, None)
            view.bounds = (75, 50, 150, 100)
            view.size = (600, 400)
            view.click(1, 100, 200, 0, None)
            self.assertEqual(view.center, (100, 100))
            keys = iter(' +ahi1 q')
            view.cv.waitKey = lambda ms: ord(next(keys))
            for _ in range(5):
                self.assertTrue(view.poll())
            view.show(first + 1, .01, 16, None)
            self.assertIs(view.pixels, first)
            self.assertEqual(view.zoom, 2)
            self.assertFalse(view.stretch)
            self.assertTrue(view.highlight)
            self.assertFalse(view.info)
            view.poll()
            self.assertEqual(view.zoom, 1)
            self.assertIsNone(view.center)
            view.poll()
            view.show(first + 1, .01, 16, None)
            np.testing.assert_array_equal(view.pixels, 1)
            self.assertFalse(view.poll())

    def test_opencv_render_highlights_clipping_without_modifying_raw_image(self):
        try:
            import cv2
        except ImportError:
            self.skipTest('optional OpenCV package unavailable')
        pixels = np.full((1024, 1024), 500, dtype=np.uint16)
        pixels[500, 500] = 4095
        original = pixels.copy()
        with patch.dict('os.environ', DISPLAY=':0'), patch.object(cv2, 'imshow') as show:
            view = LiveView()
            view.highlight = True
            view.show(pixels, .1, 12, -10)
            image = show.call_args.args[1]
            np.testing.assert_array_equal(image[500, 500], [0, 0, 255])
            self.assertEqual(image.dtype, np.uint8)
            np.testing.assert_array_equal(original, pixels)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds

    sleep = advance


class FakeCamera:
    """Deliver numbered frames at camera time, independent of writer delays."""
    CameraModel = 'Fake'
    SerialNumber = 'TEST-1'
    available_options_PixelEncoding = ['Mono16']
    ImageSizeBytes = 8 * 8 * 2
    min_ExposureTime = 0.001
    max_ExposureTime = 1000.0

    def __init__(self, clock):
        self.clock = clock
        self.buffers = 0
        self.running = False
        self.starts = []
        self.exposures = []
        self.cleanup = []
        self.scene = None

    def queue_buffer(self, size):
        if size != self.ImageSizeBytes:
            raise ValueError('incorrect buffer size')
        self.buffers += 1

    def AcquisitionStart(self):
        if self.running or not self.buffers:
            raise RuntimeError('invalid acquisition start')
        self.running = True
        self.starts.append(self.clock.now)
        self.ready = self.clock.now + self.ExposureTime

    def wait_buffer(self, timeout):
        if not self.running or not self.buffers:
            raise RuntimeError('no active acquisition or queued buffer')
        delay = max(0, self.ready - self.clock.now)
        if delay > timeout / 1000:
            self.clock.advance(timeout / 1000)
            raise TimeoutError('frame not ready')
        self.clock.advance(delay)
        if self.CycleMode == 'Continuous' and self.clock.now >= self.ready + self.buffers / self.FrameRate:
            raise RuntimeError('camera buffer overflow')
        self.buffers -= 1
        if self.CycleMode == 'Continuous':
            self.ready += 1 / self.FrameRate
        self.exposures.append(self.ExposureTime)
        value = self.scene(self.ExposureTime) if self.scene else len(self.exposures)
        return SimpleNamespace(image=np.full((8, 8), value, dtype=np.uint16))

    def AcquisitionStop(self):
        self.cleanup.append('stop')
        self.running = False

    def flush(self):
        self.cleanup.append('flush')
        self.buffers = 0


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.clock = FakeClock()
        self.cam = FakeCamera(self.clock)
        self.sdk = SimpleNamespace(DeviceCount=1, GetCamera=lambda index: nullcontext(self.cam))
        self.stop = StopRequest()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch('capture.time', self.clock))
        self.disk = stack.enter_context(patch('capture.shutil.disk_usage'))
        self.disk.return_value = SimpleNamespace(free=10**10)

    def acquire(self, command):
        args = arguments(command.split())
        capture(self.sdk, args, self.directory, self.stop)

    def frames(self):
        return sorted(self.directory.glob('frame_*.fits'))

    def test_live_cli_no_output_or_disk_check(self):
        @contextmanager
        def camera(index):
            yield self.cam

        sdk = SimpleNamespace(GetCamera=camera)
        module = SimpleNamespace(AndorSDK3=lambda: sdk)
        output = self.directory / 'unused'
        argv = ['capture.py', '10', 'keep', '250', '--live', '--frames', '3', '--output', str(output)]
        with patch.dict(sys.modules, pyAndorSDK3=module), patch.object(sys, 'argv', argv), \
                patch('capture.signal.signal'), patch('preview.LiveView') as window:
            preview = window.return_value.__enter__.return_value
            main()
            self.assertEqual(preview.show.call_count, 3)
            window.return_value.__exit__.assert_called_once()
        self.disk.assert_not_called()
        self.assertEqual(list(self.directory.iterdir()), [])
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'])
        self.acquire('10 keep 250 --frames 1')
        self.assertEqual(len(self.frames()), 1)

    def test_live_auto_exposure_and_duration(self):
        with patch('preview.LiveView') as window:
            self.acquire('10 keep 250 --live --auto --duration 0.4')
            self.assertEqual(window.return_value.__enter__.return_value.show.call_count, 2)
        self.assertEqual(self.cam.exposures, [0.01, 0.0125])
        self.assertEqual(self.frames(), [])
        self.disk.assert_not_called()

    def test_live_close_during_exposure_or_scheduled_wait(self):
        with patch('preview.LiveView') as window:
            preview = window.return_value.__enter__.return_value
            preview.poll.return_value = False
            self.acquire('200 keep 250 --live --frames 2')
            preview.show.assert_not_called()
            self.assertLess(self.clock.now, 0.2)
            preview.poll.side_effect = [True, False]
            self.acquire('10 keep 750 --live --frames 2')
            preview.show.assert_called_once()
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'] * 2)
        self.assertEqual(self.frames(), [])

    def test_scheduled_duration_stops_before_next_start(self):
        self.acquire('10 keep 750 --duration 1 --frames 5')
        self.assertEqual(self.cam.starts, [0, 0.75])
        self.assertEqual(self.clock.now, 1)
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'] * 2)
        self.assertEqual(len(self.frames()), 2)

    def test_interrupt_during_scheduled_wait(self):
        def interrupt(seconds):
            self.clock.advance(seconds)
            self.stop.request(signal.SIGINT, None)

        with patch.object(self.clock, 'sleep', side_effect=interrupt):
            self.acquire('10 keep 750 --frames 2')
        self.assertEqual(self.cam.starts, [0])
        self.assertLess(self.clock.now, 0.75)
        self.assertEqual(len(self.frames()), 1)

    def test_continuous_deadline_during_buffer_wait(self):
        self.acquire('10 keep 1000 --duration 0.25 --frames 3')
        self.assertEqual(len(self.frames()), 1)
        self.assertLessEqual(self.clock.now, 0.25)
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'])

    def test_deadline_before_first_scheduled_frame(self):
        self.acquire('100 keep 750 --duration 0.025 --frames 1')
        self.assertEqual(self.frames(), [])
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'])

    def test_sdk_timeout_only_ends_run_at_deadline(self):
        error = RuntimeError('AT_ERR_TIMEDOUT')
        error.err_code = 13

        def expire(timeout):
            self.clock.advance(timeout / 1000)
            raise error

        with patch.object(self.cam, 'wait_buffer', side_effect=expire):
            self.acquire('10 keep 250 --duration 0.125 --frames 1')
            self.assertEqual(self.clock.now, 0.125)
            with self.assertLogs(level='WARNING'), self.assertRaisesRegex(RuntimeError, 'AT_ERR_TIMEDOUT'):
                self.acquire('10 keep 250 --duration 60 --frames 1')

    def test_late_frame_returned_by_sdk_is_discarded(self):
        def late_frame(timeout):
            self.clock.advance(timeout / 1000 + 0.001)
            return SimpleNamespace(image=np.zeros((8, 8), dtype=np.uint16))

        with patch.object(self.cam, 'wait_buffer', side_effect=late_frame):
            self.acquire('10 keep 250 --duration 0.1 --frames 1')
        self.assertEqual(self.frames(), [])

    def test_camera_depth_is_independent_of_fits_storage(self):
        for encoding, reported, expected in [('Mono16', None, 16), ('Mono12', None, 12),
                                             ('Mono12Packed', None, 12), ('Mono12', '11 Bit', 11),
                                             ('Mono16', '12-bit', 12)]:
            with self.subTest(encoding=encoding, reported=reported):
                self.cam.available_options_PixelEncoding = [encoding]
                self.cam.BitDepth = reported
                self.acquire('10 keep 250 --frames 1')
                header = fits.getheader(self.frames()[0])
                self.assertEqual(header['BITDEPTH'], expected)
                self.assertEqual(header['BITPIX'], 16)
                self.assertEqual(header['PIXFMT'], encoding)

    def test_hardware_timestamp_gap_and_metadata_restoration(self):
        self.cam.TimestampClockFrequency = 1000
        self.cam.MetadataEnable = False
        self.cam.MetadataTimestamp = False
        self.cam.MetadataFrameInfo = False
        self.cam.SensorTemperature = -9.5
        ticks = iter([0, 250, 750])
        wait_buffer = self.cam.wait_buffer

        def timestamped_frame(timeout):
            self.assertTrue(self.cam.MetadataEnable and self.cam.MetadataTimestamp)
            frame = wait_buffer(timeout)
            frame.metadata = SimpleNamespace(timestamp=next(ticks))
            return frame

        with patch.object(self.cam, 'wait_buffer', side_effect=timestamped_frame), self.assertLogs(level='WARNING') as logs:
            self.acquire('10 keep 250 --frames 3')
        self.assertEqual(len(logs.output), 1)
        self.assertIn('gap before frame 3', logs.output[0])
        header = fits.getheader(self.frames()[-1])
        self.assertEqual(header['CAMTICKS'], 750)
        self.assertEqual(header['TICKFREQ'], 1000)
        self.assertEqual(header['INTERVAL'], 0.25)
        self.assertEqual(header['CCD-TEMP'], -9.5)
        self.assertFalse(self.cam.MetadataEnable)
        self.assertFalse(self.cam.MetadataTimestamp)

    def test_incomplete_metadata_support_does_not_prevent_capture(self):
        self.cam.TimestampClockFrequency = 1000
        self.cam.MetadataEnable = False
        with self.assertLogs(level='WARNING'):
            self.acquire('10 keep 250 --frames 1')
        self.assertFalse(self.cam.MetadataEnable)
        self.assertNotIn('CAMTICKS', fits.getheader(self.frames()[0]))

    def test_live_auto_failed_start_flushes_without_stop_and_reports_frame(self):
        start = self.cam.AcquisitionStart
        failure = RuntimeError('17 (AT_ERR_COMM)')

        def fail_second_start():
            if self.cam.starts:
                raise failure
            start()

        self.cam.CameraAcquiring = False
        with patch('preview.LiveView') as window, \
                patch.object(self.cam, 'AcquisitionStart', side_effect=fail_second_start), \
                self.assertLogs(level='ERROR') as logs, self.assertRaises(RuntimeError) as caught:
            self.acquire('10 keep 250 --live --auto --frames 2')
        self.assertIs(caught.exception, failure)
        self.assertIn('frame 2', logs.output[0])
        self.assertEqual(self.cam.cleanup, ['stop', 'flush', 'flush'])
        self.assertEqual(self.cam.buffers, 0)
        window.return_value.__exit__.assert_called_once()

    def test_partial_start_cleanup_cannot_replace_communication_error(self):
        failure = RuntimeError('17 (AT_ERR_COMM)')
        self.cam.CameraAcquiring = True
        with patch.object(self.cam, 'AcquisitionStart', side_effect=failure), \
                patch.object(self.cam, 'AcquisitionStop', side_effect=RuntimeError('5 (AT_ERR_NOTWRITABLE)')) as stop, \
                patch.object(self.cam, 'flush', side_effect=RuntimeError('flush failed')) as flush, \
                self.assertLogs(level='WARNING') as logs, self.assertRaises(RuntimeError) as caught:
            self.acquire('10 keep 250 --frames 1')
        self.assertIs(caught.exception, failure)
        stop.assert_called_once()
        flush.assert_called_once()
        self.assertIn('AT_ERR_NOTWRITABLE', ' '.join(logs.output))
        self.assertIn('flush failed', ' '.join(logs.output))

    def test_persistent_timeout_is_bounded_and_flushes_every_attempt(self):
        for mode in ('continuous', 'scheduled'):
            with self.subTest(mode=mode), self.assertLogs(level='WARNING') as logs:
                self.cam.cleanup.clear()
                self.cam.starts.clear()
                self.clock.now = 0
                with patch.object(self.cam, 'wait_buffer', side_effect=TimeoutError('SDK timeout')):
                    with self.assertRaisesRegex(TimeoutError, 'SDK timeout'):
                        self.acquire(f'10 keep 250 --frames 1 --mode {mode}')
                self.assertEqual(self.cam.starts, [0, 1, 3, 8])
                self.assertEqual(self.cam.cleanup, ['stop', 'flush'] * 4)
                self.assertIn('exhausted', logs.output[-1])
                self.assertEqual(self.frames(), [])

    def test_live_auto_recovers_failed_start_without_recreating_window(self):
        start = self.cam.AcquisitionStart
        error = RuntimeError('AT_ERR_COMM')
        error.err_code = 17
        attempts = []

        def intermittent_start():
            attempts.append(self.clock.now)
            if len(attempts) in (2, 4):
                raise error
            start()

        with patch.object(self.cam, 'AcquisitionStart', side_effect=intermittent_start), \
                patch('preview.LiveView') as window, self.assertLogs(level='INFO') as logs:
            self.acquire('10 keep 250 --live --auto --frames 3')
            window.assert_called_once()
            self.assertEqual(window.return_value.__enter__.return_value.show.call_count, 3)
        self.assertEqual(attempts, [0, .25, 1.25, 1.5, 2.5])
        self.assertEqual(self.cam.exposures, [.01, .0125, .015625])
        self.assertEqual(sum('recovered at frame' in msg for msg in logs.output), 2)
        self.assertEqual(self.frames(), [])

    def test_restart_continuous_stream_keeps_file_sequence(self):
        wait = self.cam.wait_buffer
        calls = []

        def interrupted(timeout):
            calls.append(timeout)
            if len(calls) == 2:
                raise TimeoutError('buffer stalled')
            return wait(timeout)

        with patch.object(self.cam, 'wait_buffer', side_effect=interrupted), self.assertLogs(level='WARNING'):
            self.acquire('10 keep 250 --frames 3')
        self.assertEqual(len(self.cam.starts), 2)
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'] * 2)
        self.assertEqual([fits.getheader(path)['FRAMENO'] for path in self.frames()], [1, 2, 3])
        self.assertEqual([fits.getdata(path)[0, 0] for path in self.frames()], [1, 2, 3])

    def test_reopen_original_serial_after_reordering_preserves_gain_exposure_and_cooling(self):
        replacement = FakeCamera(self.clock)
        other = FakeCamera(self.clock)
        other.SerialNumber = 'OTHER'
        for cam in (self.cam, replacement):
            cam.SensorCooling = False
            cam.TargetSensorTemperature = 5
            cam.available_options_SimplePreAmpGainControl = ['low', 'high']
        self.cam.SimplePreAmpGainControl = 'high'
        replacement.SimplePreAmpGainControl = 'low'
        closed = []

        @contextmanager
        def open_camera(index):
            cam = (other, replacement)[index] if closed else self.cam
            try:
                yield cam
            finally:
                self.assertFalse(cam.running)
                closed.append(cam)

        wait = self.cam.wait_buffer
        def disconnect(timeout):
            if self.cam.exposures:
                error = RuntimeError('AT_ERR_COMM')
                error.err_code = 17
                raise error
            return wait(timeout)

        self.sdk = SimpleNamespace(DeviceCount=2, GetCamera=open_camera)
        with patch.object(self.cam, 'wait_buffer', side_effect=disconnect), self.assertLogs(level='WARNING'):
            self.acquire('10 keep 250 --auto --frames 2 --cooler -10')
        self.assertEqual(closed, [self.cam, other, replacement])
        self.assertEqual(other.starts, [])
        self.assertEqual(replacement.exposures, [.0125])
        self.assertEqual(replacement.SimplePreAmpGainControl, 'high')
        for cam in (self.cam, replacement):
            self.assertFalse(cam.SensorCooling)
            self.assertEqual(cam.TargetSensorTemperature, 5)
        headers = [fits.getheader(path) for path in self.frames()]
        self.assertEqual([h['EXPTIME'] for h in headers], [.01, .0125])
        self.assertEqual([h['SERIAL'] for h in headers], ['TEST-1'] * 2)

    def test_missing_serial_after_disconnect_never_uses_different_device(self):
        other = FakeCamera(self.clock)
        other.SerialNumber = 'OTHER'
        with patch.object(self.sdk, 'GetCamera', side_effect=[nullcontext(self.cam), nullcontext(other),
                                                              nullcontext(other)]), \
                patch.object(self.cam, 'wait_buffer', side_effect=TimeoutError()), \
                self.assertLogs(level='WARNING'), self.assertRaisesRegex(ValueError, 'TEST-1'):
            self.acquire('10 keep 250 --frames 1')
        self.assertEqual(other.starts, [])
        self.assertEqual(self.clock.now, 8)

    def test_deadline_and_preview_quit_cancel_retry_delay(self):
        with patch.object(self.cam, 'wait_buffer', side_effect=TimeoutError()), self.assertLogs(level='WARNING'):
            self.acquire('10 keep 250 --duration 0.4')
            self.assertEqual(self.clock.now, 0.4)
            self.assertEqual(self.cam.starts, [0])
            with patch('preview.LiveView') as window:
                window.return_value.__enter__.return_value.poll.return_value = False
                error = RuntimeError('AT_ERR_COMM')
                error.err_code = 17
                self.cam.wait_buffer.side_effect = error
                self.acquire('10 keep 250 --live --frames 1')
            self.assertEqual(self.clock.now, 0.4)
            self.assertEqual(len(self.cam.starts), 2)

    def test_disk_timeout_is_never_retried(self):
        with patch('capture.write_fits', side_effect=TimeoutError('storage timeout')), \
                self.assertRaisesRegex(TimeoutError, 'storage timeout'):
            self.acquire('10 keep 250 --frames 2')
        self.assertEqual(self.cam.starts, [0])

    def test_flush_even_if_stop_fails(self):
        with patch.object(self.cam, 'AcquisitionStop', side_effect=RuntimeError('stop failed')):
            with self.assertRaisesRegex(RuntimeError, 'stop failed'):
                self.acquire('10 keep 250 --frames 1')
        self.assertEqual(self.cam.cleanup, ['flush'])

    def test_disk_reserve_exhausted_mid_stream(self):
        self.disk.side_effect = [SimpleNamespace(free=10**10), SimpleNamespace(free=5 * 10**9)]
        with self.assertRaisesRegex(RuntimeError, 'disk reserve'):
            self.acquire('10 keep 250 --frames 2 --reserve-gb 5')
        self.assertEqual(len(self.frames()), 1)
        self.assertEqual(len(self.cam.exposures), 1)
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'])

    def test_write_error_stops_stream_and_preserves_prior_frame(self):
        def write_once(path, pixels, metadata):
            if metadata['FRAMENO'] == 2:
                raise OSError('write failed')
            write_fits(path, pixels, metadata)

        with patch('capture.write_fits', side_effect=write_once):
            with self.assertRaisesRegex(OSError, 'write failed'):
                self.acquire('10 keep 250 --frames 3')
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'])
        self.assertEqual(len(self.frames()), 1)
        np.testing.assert_array_equal(fits.getdata(self.frames()[0]), 1)

    def test_continuous_catches_up_after_slow_write(self):
        def slow_first_write(path, pixels, metadata):
            if metadata['FRAMENO'] == 1:
                self.clock.advance(0.6)  # Two more frames arrive during this write.
            write_fits(path, pixels, metadata)

        with patch('capture.write_fits', side_effect=slow_first_write):
            self.acquire('10 keep 250 --frames 6')
        self.assertEqual(self.cam.starts, [0])
        self.assertAlmostEqual(self.clock.now, 1.26)
        self.assertEqual(len(self.frames()), 6)
        for number, path in enumerate(self.frames(), 1):
            pixels, header = fits.getdata(path, header=True)
            self.assertEqual(header['FRAMENO'], number)
            np.testing.assert_array_equal(pixels, number)

    def test_auto_converges_and_records_actual_exposure(self):
        self.cam.scene = lambda seconds: round(seconds * 1_500_000)
        self.acquire('10 keep 250 --auto --frames 8')
        self.assertEqual(len(self.frames()), 8)
        for seconds in self.cam.exposures[-3:]:
            self.assertAlmostEqual(seconds, 0.020, delta=0.002)
        for path, seconds in zip(self.frames(), self.cam.exposures):
            self.assertAlmostEqual(fits.getheader(path)['EXPTIME'], seconds)

    def test_auto_uses_camera_readback_after_quantization(self):
        start = self.cam.AcquisitionStart

        def quantized_start():
            if not self.cam.starts:
                self.cam.ExposureTime = 0.0096
            start()

        with patch.object(self.cam, 'AcquisitionStart', side_effect=quantized_start):
            self.acquire('10 keep 250 --auto --frames 2')
        self.assertAlmostEqual(fits.getheader(self.frames()[0])['EXPTIME'], 0.0096)
        self.assertAlmostEqual(self.cam.exposures[1], 0.0096 * 1.25)

    def test_invalid_exposure_rejected_before_acquisition(self):
        self.cam.min_ExposureTime = 0.015
        with self.assertRaisesRegex(ValueError, 'initial exposure'):
            self.acquire('10 keep 250 --frames 1')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.acquire('10 keep 250 --max-exposure 12 --frames 1')
        self.assertEqual(self.cam.starts, [])

    def test_auto_respects_camera_maximum(self):
        self.cam.max_ExposureTime = 0.011
        self.cam.scene = lambda seconds: 0
        self.acquire('10 keep 250 --auto --frames 3')
        self.assertLessEqual(max(self.cam.exposures), self.cam.max_ExposureTime)
        self.assertEqual(len(self.frames()), 3)

    def test_auto_respects_camera_minimum(self):
        self.cam.min_ExposureTime = 0.008
        self.cam.scene = lambda seconds: 65535
        self.acquire('10 keep 250 --auto --frames 3')
        self.assertGreaterEqual(min(self.cam.exposures), self.cam.min_ExposureTime)
        self.assertEqual(len(self.frames()), 3)

    def test_auto_settles_with_stable_light_between_integer_steps(self):
        self.cam.scene = lambda seconds: round(seconds * 1_000_000)
        self.acquire('1 keep 500 --auto --target 1500 --sat-limit 3800 --frames 12')
        self.assertEqual(len(set(self.cam.exposures[-4:])), 1, self.cam.exposures)
        self.assertAlmostEqual(self.cam.exposures[-1], 0.0015)

    def test_sigterm_finishes_pending_frame_and_allows_reopening(self):
        handlers = {}
        closed = []

        @contextmanager
        def open_camera(index):
            self.assertFalse(self.cam.running)
            self.assertEqual(self.cam.buffers, 0)
            try:
                yield self.cam
            finally:
                closed.append(index)

        def interrupt(timeout):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            return wait_buffer(timeout)

        wait_buffer = self.cam.wait_buffer
        sdk = SimpleNamespace(GetCamera=open_camera)
        module = SimpleNamespace(AndorSDK3=lambda: sdk)
        argv = ['capture.py', '10', 'keep', '250', '--output', str(self.directory)]
        with patch.dict(sys.modules, pyAndorSDK3=module), patch('capture.logging'), \
                patch('capture.signal.signal', side_effect=handlers.__setitem__):
            with patch.object(self.cam, 'wait_buffer', side_effect=interrupt), \
                    patch.object(sys, 'argv', argv + ['--frames', '3']):
                main()
            self.assertEqual(closed, [0])
            self.assertEqual(len(self.cam.exposures), 1)
            with patch.object(sys, 'argv', argv + ['--frames', '1']):
                main()
        self.assertEqual(closed, [0, 0])
        self.assertEqual(self.cam.cleanup, ['stop', 'flush'] * 2)
        self.assertEqual(len(list(self.directory.glob('*/frame_000001.fits'))), 2)


if __name__ == '__main__':
    unittest.main()
