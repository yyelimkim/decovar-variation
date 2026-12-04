import sys, ufoLib2
d = ufoLib2.Font.open('../sources/2-build/DecovarAlpha-Regular24.ufo')
k = ufoLib2.Font.open('../sources/2-build/DecovarAlpha-Regular24SkelA.ufo')
def bb(c):
    xs=[p.x for p in c.points]; ys=[p.y for p in c.points]; return (round(min(xs)),round(min(ys)),round(max(xs)),round(max(ys)))
def area(c):
    pts=[(p.x,p.y) for p in c.points if p.type]; return abs(sum(pts[i][0]*pts[(i+1)%len(pts)][1]-pts[(i+1)%len(pts)][0]*pts[i][1] for i in range(len(pts)))/2)
for name in sys.argv[1:]:
    print('==',name, 'contours', len(d[name].contours), 'upm', d.info.unitsPerEm)
    for i,(a,b) in enumerate(zip(d[name].contours,k[name].contours)):
        A0,A1=area(a),area(b)
        ch = 'same' if abs(A0-A1)<1 else f'{A1/A0:.2f}x'
        print(f'{i:3d} n{len(a.points):3d} def{bb(a)} area{A0:8.0f} -> skel {ch} {bb(b) if ch!="same" else ""}')
