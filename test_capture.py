"""Run with: python -m unittest -v test_capture"""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from astropy.io import fits

from capture import write_fits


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


if __name__ == '__main__':
    unittest.main()
