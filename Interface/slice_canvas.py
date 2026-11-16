"""Fast Qt painting for slice images, retaining Matplotlib view coordinates.

The axes/artists still own physical aspect, limits, colormaps and input events.
Only the screen presentation bypasses Agg's repeated full-viewport image
resampling. Source-sized, owned QImages are scaled/composited by Qt instead.
"""
import weakref

import numpy as np
from PySide6 import QtCore, QtGui
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.image import AxesImage
from matplotlib.text import Text


def color(rgba):
    return QtGui.QColor.fromRgbF(*map(float, rgba))


class SliceCanvas(FigureCanvasQTAgg):
    supports_blit = False

    def __init__(self, figure, axes):
        self.axes = axes
        self._image_cache = weakref.WeakKeyDictionary()
        super().__init__(figure)

    def clear_image_cache(self):
        self._image_cache.clear()

    def draw(self):
        # Keep axes transforms ready for Matplotlib mouse events and scene zoom
        # restoration, without rasterizing the figure through Agg.
        if self._is_drawing:
            return
        self.axes.apply_aspect()
        self.figure.stale = False
        self.update()

    def _image(self, artist):
        values = artist.get_array()
        alpha = artist.get_alpha()
        cmap = artist.get_cmap()
        style = (artist.get_clim(), id(cmap),
                 id(alpha) if isinstance(alpha, np.ndarray) else alpha)
        previous = self._image_cache.get(artist)
        if previous is not None and previous[0] is values and previous[1] == style:
            return previous[2]
        rgba = np.ascontiguousarray(artist.to_rgba(values, alpha=alpha, bytes=True))
        # Own the backing memory: never keep a QImage pointing at a temporary
        # NumPy buffer. Retain values too, preventing stale hits from id reuse.
        image = QtGui.QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0],
                             QtGui.QImage.Format.Format_RGBA8888).copy()
        self._image_cache[artist] = (values, style, image)
        return image

    def _paint_image(self, painter, artist, ratio, height):
        image = self._image(artist)
        left, right, bottom, top = artist.get_extent()
        first, last = (top, bottom) if artist.origin == 'upper' else (bottom, top)
        corners = self.axes.transData.transform(((left, first), (right, last)))
        x0, x1 = corners[:, 0] / ratio
        y0, y1 = (height - corners[:, 1]) / ratio
        # Signed scales preserve origin='lower', reversed axes and physical
        # aspect. Clipping happens in widget coordinates before this transform.
        transform = QtGui.QTransform((x1-x0)/image.width(), 0., 0.,
                                      (y1-y0)/image.height(), x0, y0)
        painter.setTransform(transform, True)
        painter.drawImage(QtCore.QPointF(0., 0.), image)

    def _paint_text(self, painter, artist, ratio, height):
        position = artist.get_transform().transform(artist.get_position())
        x, y = position[0]/ratio, (height-position[1])/ratio
        font = QtGui.QFont(artist.get_fontfamily()[0])
        font.setPixelSize(max(1, round(artist.get_fontsize()*self.figure.dpi/72./ratio)))
        font.setBold(artist.get_fontweight() in ('bold', 'heavy', 'black', 700, 800, 900))
        font.setItalic(artist.get_fontstyle() in ('italic', 'oblique'))
        painter.setFont(font)
        from matplotlib.colors import to_rgba
        painter.setPen(color(to_rgba(artist.get_color())))
        metrics = QtGui.QFontMetricsF(font)
        text = artist.get_text()
        width = metrics.horizontalAdvance(text)
        if artist.get_ha() == 'center':
            x -= width/2
        elif artist.get_ha() == 'right':
            x -= width
        if artist.get_va() in ('center', 'center_baseline'):
            y += (metrics.ascent()-metrics.descent())/2
        elif artist.get_va() == 'top':
            y += metrics.ascent()
        elif artist.get_va() == 'bottom':
            y -= metrics.descent()
        painter.drawText(QtCore.QPointF(x, y), text)

    def paint_slice(self, painter):
        """Paint source-resolution images; also usable for snapshot validation."""
        self.axes.apply_aspect()
        ratio = self.device_pixel_ratio
        height = self.figure.bbox.height
        bounds = self.axes.bbox
        clip = QtCore.QRectF(bounds.x0/ratio, (height-bounds.y1)/ratio,
                             bounds.width/ratio, bounds.height/ratio)
        painter.fillRect(self.rect(), color(self.figure.get_facecolor()))
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        # Stable ordering also preserves image/text ties from the old axes.
        artists = sorted((a for a in self.axes.get_children()
                          if isinstance(a, (AxesImage, Text)) and a.get_visible()),
                         key=lambda a: a.get_zorder())
        for artist in artists:
            if isinstance(artist, Text) and not artist.get_text():
                continue
            painter.save()
            try:
                if artist.get_clip_on():
                    painter.setClipRect(clip)
                if isinstance(artist, AxesImage):
                    self._paint_image(painter, artist, ratio, height)
                else:
                    self._paint_text(painter, artist, ratio, height)
            finally:
                painter.restore()
        self.figure.stale = False

    def paintEvent(self, event):
        self._draw_idle()
        painter = QtGui.QPainter(self)
        try:
            self.paint_slice(painter)
        finally:
            painter.end()
