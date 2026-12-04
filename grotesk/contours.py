"""draw every contour of a glyph from a UFO, colour-coded, with index and direction."""
import sys, colorsys
import ufoLib2
from fontTools.pens.recordingPen import RecordingPen
from PIL import Image, ImageDraw
ufo = ufoLib2.Font.open(sys.argv[1]); name = sys.argv[2]; out = sys.argv[3]
g = ufo[name]; S = 0.7; W = int((g.width + 200) * S); H = int(1100 * S)
im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
def tx(p): return (p[0] * S + 100 * S, H - (p[1] + 250) * S)
def flat(c):
    pts = []; prev = None
    for seg in c.segments if hasattr(c,'segments') else []: pass
    return [ (p.x, p.y) for p in c.points if p.type ]  # on-curve only approx
for i, c in enumerate(g.contours):
    col = tuple(int(v * 255) for v in colorsys.hsv_to_rgb((i * 0.137) % 1, 0.9, 0.85))
    pts = [(p.x, p.y) for p in c.points]
    area = sum(pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1] for k in range(len(pts))) / 2
    d.polygon([tx(p) for p in pts], outline=col, fill=None)
    cx = sum(p[0] for p in pts) / len(pts); cy = sum(p[1] for p in pts) / len(pts)
    d.text(tx((cx, cy)), f'{i}{"+" if area > 0 else "-"}{len(pts)}', fill=col)
im.save(out)
for i, c in enumerate(g.contours):
    pts = [(round(p.x), round(p.y), p.type or 'off') for p in c.points]
    print(i, len(pts), pts[:6], '...')
