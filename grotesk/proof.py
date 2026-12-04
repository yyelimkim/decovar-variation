"""Render a proof sheet: one row per axis at max (plus default), via instancer + FreeType."""
import sys, numpy as np
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools.pens.freetypePen import FreeTypePen
from PIL import Image, ImageDraw
vf = TTFont(sys.argv[1]); out = sys.argv[2]; text = sys.argv[3] if len(sys.argv) > 3 else 'HAKORS bek4'
wt = float(sys.argv[4]) if len(sys.argv) > 4 else None
upm = vf['head'].unitsPerEm; axes = [a.axisTag for a in vf['fvar'].axes]
rows = [('default', {})] + [(t, {t: 1000}) for t in axes if t != 'wght']
H = 110; s = H * 0.75 / upm; rowimgs = []
for label, loc in rows:
    full = {t: 0 for t in axes if t != 'wght'}; full.update(loc)
    if wt: full['wght'] = wt
    f = instancer.instantiateVariableFont(vf, full, inplace=False)
    cmap = f.getBestCmap(); gs = f.getGlyphSet(); hmtx = f['hmtx']
    pen = FreeTypePen(gs); x = 0
    from fontTools.pens.transformPen import TransformPen
    for ch in text:
        g = cmap.get(ord(ch))
        if not g: continue
        gs[g].draw(TransformPen(pen, (1, 0, 0, 1, x, 0))); x += hmtx[g][0]
    W = int(x * s) + 40
    a = pen.array(width=W, height=H, transform=(s, 0, 0, s, 20, H * 0.22))
    im = Image.fromarray((255 - a * 255).astype('uint8'))
    d = ImageDraw.Draw(im); d.text((2, 0), label, fill=140); rowimgs.append(im)
Wm = max(i.width for i in rowimgs); cols = 2; per = (len(rowimgs) + 1) // cols
sheet = Image.new('L', (Wm * cols, H * per), 255)
for k, im in enumerate(rowimgs): sheet.paste(im, ((k // per) * Wm, (k % per) * H))
sheet.save(out); print(out, sheet.size)
