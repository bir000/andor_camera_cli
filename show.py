#!/usr/bin/env python3

import argparse

from astropy.io import fits
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description="Display a FITS camera frame")
parser.add_argument("path")
pixels = fits.getdata(parser.parse_args().path, memmap=False)
print("dtype:", pixels.dtype)
print("min:", pixels.min(), "max:", pixels.max())

plt.imshow(pixels, cmap="gray", vmin=pixels.min(), vmax=pixels.max())
plt.colorbar(label="Camera counts")
plt.show()
