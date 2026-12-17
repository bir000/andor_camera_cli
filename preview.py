"""OpenCV display for capture.py --live. No camera or filesystem access."""

import os
import sys
import time

import numpy as np


def crop_bounds(shape, center, zoom):
    """Keep the crop inside the sensor even when the selected point is at an edge."""
    h, w = shape
    x, y = center if center is not None else (w // 2, h // 2)
    width, height = max(1, w // zoom), max(1, h // zoom)
    left = min(max(0, x - width // 2), w - width)
    top = min(max(0, y - height // 2), h - height)
    return left, top, width, height


def grayscale(pixels, depth, stretch):
    """Map only the displayed crop to 8 bits, preserving the original ADUs."""
    low, high = 0, (1 << depth) - 1
    if stretch:
        step = max(1, max(pixels.shape) // 512)
        lo, hi = np.percentile(pixels[::step, ::step], [1, 99.9])
        if hi <= lo:
            lo, hi = pixels.min(), pixels.max()
        if hi > lo:
            low, high = float(lo), float(hi)
    scaled = pixels.astype(np.float32)
    scaled -= low
    scaled *= 255 / (high - low)
    return np.clip(scaled, 0, 255, out=scaled).round().astype(np.uint8)


class LiveView:
    title = 'Andor | Live view'

    def __init__(self):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError('--live requires OpenCV. Run python -m pip install opencv-python') from exc
        if sys.platform.startswith('linux') and not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
            raise RuntimeError('--live requires a graphical desktop')
        self.cv = cv2
        self.zoom = 1
        self.center = None
        self.stretch = self.info = True
        self.highlight = self.frozen = self.dirty = False
        self.pixels = None
        self.last_frame = None

    def __enter__(self):
        cv = self.cv
        try:
            cv.namedWindow(self.title, cv.WINDOW_NORMAL | cv.WINDOW_GUI_NORMAL)
            cv.resizeWindow(self.title, 800, 800)
            cv.setMouseCallback(self.title, self.click)
        except cv.error as exc:
            raise RuntimeError('--live needs a GUI build of opencv-python and a working display') from exc
        return self

    def __exit__(self, *args):
        try:
            self.cv.destroyWindow(self.title)
        except self.cv.error:
            pass  # The window manager may already have closed it.

    def click(self, event, x, y, flags, userdata):
        if event != self.cv.EVENT_LBUTTONDOWN or self.pixels is None:
            return
        # HighGUI reports coordinates in the image passed to imshow, even after resizing.
        left, top, w, h = self.bounds
        width, height = self.size
        if 0 <= x < width and 0 <= y < height:
            self.center = left + x * w // width, top + y * h // height
            self.dirty = True

    def poll(self):
        """Pump HighGUI events, including while waiting for the camera."""
        cv = self.cv
        try:
            key = cv.waitKey(1) & 0xff
            if key in (27, ord('q'), ord('Q')) or cv.getWindowProperty(self.title, cv.WND_PROP_VISIBLE) < 1:
                return False
        except cv.error:
            return False
        char = chr(key).lower()
        if char in '+=':
            self.zoom = min(16, self.zoom * 2)
        elif char == '-':
            self.zoom = max(1, self.zoom // 2)
        elif char == '1':
            self.zoom, self.center = 1, None
        elif char == 'a':
            self.stretch = not self.stretch
        elif char == 'h':
            self.highlight = not self.highlight
        elif char == 'i':
            self.info = not self.info
        elif char == ' ':
            self.frozen = not self.frozen
        if self.pixels is not None and (self.dirty or char in '+=-1ahi '):
            self.draw()
        return True

    def show(self, pixels, exposure, depth, temperature):
        now = time.monotonic()
        dt = now - self.last_frame if self.last_frame is not None else 0
        self.last_frame = now
        if self.frozen and self.pixels is not None:
            return
        self.pixels = pixels
        self.depth = depth
        fps = f'{1 / dt:.1f} fps' if dt > 0 else '-- fps'
        self.status = f'{exposure * 1000:.4g} ms    {fps}    {depth}-bit'
        if temperature is not None and np.isfinite(temperature):
            self.status += f'    {temperature:.1f} C'
        self.draw()

    def draw(self):
        cv = self.cv
        h, w = self.pixels.shape
        scale = 1024 / max(w, h)
        self.size = max(1, round(w * scale)), max(1, round(h * scale))
        self.bounds = crop_bounds(self.pixels.shape, self.center, self.zoom)
        x, y, width, height = self.bounds
        crop = self.pixels[y:y + height, x:x + width]
        gray = grayscale(crop, self.depth, self.stretch)
        interpolation = cv.INTER_AREA if width > self.size[0] else cv.INTER_NEAREST
        gray = cv.resize(gray, self.size, interpolation=interpolation)
        image = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
        if self.highlight:
            mask = (crop >= (1 << self.depth) - 1).astype(np.float32)
            image[cv.resize(mask, self.size, interpolation=interpolation) > 0] = (0, 0, 255)
        if self.info:
            if self.center is not None:
                cx = (self.center[0] - x) * self.size[0] // width
                cy = (self.center[1] - y) * self.size[1] // height
                cv.circle(image, (cx, cy), 17, (80, 220, 255), 1, cv.LINE_AA)
            stretch = 'Auto stretch' if self.stretch else 'Full range'
            detail = f'{self.zoom}x    {stretch}    Peak {crop.max()} ADU'
            if self.highlight:
                detail += '    Clipping in red'
            self.label(image, detail, self.size[1] - 17)
        if self.info or self.frozen:
            state = 'FROZEN' if self.frozen else 'LIVE'
            self.label(image, state + ('    ' + self.status if self.info else ''), 32)
        cv.imshow(self.title, image)
        self.dirty = False

    def label(self, image, text, y):
        cv = self.cv
        font = cv.FONT_HERSHEY_SIMPLEX
        width = cv.getTextSize(text, font, .68, 1)[0][0]
        cv.rectangle(image, (8, y - 24), (width + 32, y + 9), (24, 24, 24), -1)
        cv.putText(image, text, (20, y), font, .68, (240, 240, 240), 1, cv.LINE_AA)
