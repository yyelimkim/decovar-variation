"""big render: python big.py font.ttf out.png TEXT wght SKLA [height]"""
import sys
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools.pens.freetypePen import FreeTypePen
from fontTools.pens.transformPen import TransformPen
from PIL import Image
vf = TTFont(sys.argv[1]); text = sys.argv[3]; H = int(sys.argv[6]) if len(sys.argv) > 6 else 300
rows = []
for line in text.split('|'):
    f = instancer.instantiateVariableFont(vf, {'wght': float(sys.argv[4]), 'SKLA': float(sys.argv[5])}, inplace=False)
    cmap, gs, hm = f.getBestCmap(), f.getGlyphSet(), f['hmtx']; pen = FreeTypePen(gs); x = 0
    for ch in line:
        g = cmap.get(ord(ch)); gs[g].draw(TransformPen(pen, (1, 0, 0, 1, x, 0))); x += hm[g][0]
    s = H * 0.72 / f['head'].unitsPerEm
    a = pen.array(width=int(x * s) + 40, height=H, transform=(s, 0, 0, s, 20, H * 0.15))
    rows.append(Image.fromarray((255 - a * 255).astype('uint8')))
W = max(r.width for r in rows); sheet = Image.new('L', (W, H * len(rows)), 255)
for i, r in enumerate(rows): sheet.paste(r, (0, i * H))
sheet.save(sys.argv[2])
