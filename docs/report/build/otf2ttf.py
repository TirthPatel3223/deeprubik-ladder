import sys, glob, os
sys.path.insert(0, "./pylib")
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

def convert(src, dst, family, style, ps):
    f = TTFont(src)
    gs = f.getGlyphSet()
    quad = {}
    for g in f.getGlyphOrder():
        tp = TTGlyphPen(gs)
        gs[g].draw(Cu2QuPen(tp, 1.0, reverse_direction=True))
        quad[g] = tp.glyph()
    f["loca"] = newTable("loca")
    f["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = f.getGlyphOrder()
    glyf.glyphs = quad
    del f["CFF "]
    if "VORG" in f: del f["VORG"]
    f["head"].glyphDataFormat = 0
    f["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for k in ("maxZones maxTwilightPoints maxStorage maxFunctionDefs maxInstructionDefs "
              "maxStackElements maxSizeOfInstructions maxComponentElements").split():
        setattr(maxp, k, 0)
    maxp.maxZones = 1
    maxp.maxComponentDepth = 0
    post = f["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = f.getGlyphOrder()
    f.sfntVersion = "\x00\x01\x00\x00"
    f["OS/2"].fsType = 8
    n = f["name"]
    n.names = [r for r in n.names if r.nameID not in (1, 2, 3, 4, 6, 16, 17)]
    full = family if style == "Regular" else f"{family} {style}"
    for nid, val in ((1, family), (2, style), (3, f"{ps};converted from Latin Modern (GUST e-foundry)"), (4, full), (6, ps)):
        n.setName(val, nid, 3, 1, 0x409)
        n.setName(val, nid, 1, 0, 0)
    f.save(dst)
    print("ok", dst)

os.makedirs("../lmfont/ttf", exist_ok=True)
for fn, fam, sty, ps in [("lmroman10-regular", "LM Roman TT", "Regular", "LMRomanTT-Regular"),
                         ("lmroman10-bold", "LM Roman TT", "Bold", "LMRomanTT-Bold"),
                         ("lmroman10-italic", "LM Roman TT", "Italic", "LMRomanTT-Italic"),
                         ("lmroman10-bolditalic", "LM Roman TT", "Bold Italic", "LMRomanTT-BoldItalic"),
                         ("lmmono10-regular", "LM Mono TT", "Regular", "LMMonoTT-Regular")]:
    convert(f"../lmfont/x/{fn}.otf", f"../lmfont/ttf/{fn}-tt.ttf", fam, sty, ps)
