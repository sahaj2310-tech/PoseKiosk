"""Pure NumPy geometry for the native Qt Quick items (no Qt imports here).

* :mod:`.stroke_geo` - skeleton / ghost strokes, joint dots, rings as antialiased triangle lists.
* :mod:`.mannequin_geo` - the shaded, depth-sorted 3D-looking coach figure, projection, picking and pointer rays.

Both produce vertex buffers in the ``QSGGeometry::ColoredPoint2D`` layout (``float32 x, y`` + premultiplied
``uint8 r, g, b, a``) so the items' ``updatePaintNode`` only copies memory.
"""
from __future__ import annotations

__all__ = ["stroke_geo", "mannequin_geo"]
