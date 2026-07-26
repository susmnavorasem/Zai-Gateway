"""
ZAI Gateway Manager вЂ” high-quality application icon generator.

Design: a dark charcoal 3D box (isometric / slight angle, top + right side
visible), with a bold glossy electric-blue "Z" on the front face and a soft
diffuse radial glow lit from below the box. Background is fully transparent.

Quality strategy (no "РєСѓР±РёРєРё" / pixelation):
  * Everything is drawn on a SUPERSAMPLED canvas (RENDER = MASTER * SS),
    then downscaled with LANCZOS so all edges are smoothly anti-aliased.
  * The .ico files embed MULTIPLE resolutions (16..256). Every embedded frame
    is produced by LANCZOS-downscaling the 1024px master (never nearest).
  * The under-glow is built by Gaussian-blurring a filled ellipse, which gives
    a smooth radial alpha falloff with no banding.

Only the under-glow color changes between the four state variants; the box and
the blue Z stay identical so the tray/state icons read as one family.

Re-run:  C:\\Python314\\python.exe make_zai_icon.py
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ASSETS = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Resolution / supersampling
# ---------------------------------------------------------------------------
MASTER = 1024          # final master PNG size
SS = 4                 # supersample factor -> render at 4096x4096
R = MASTER * SS        # render canvas edge
ICON_SIZES = [16, 24, 32, 48, 64, 128, 256]

# ---------------------------------------------------------------------------
# Palette  (RGB tuples)
# ---------------------------------------------------------------------------
# Box faces (dark charcoal). Front is the focal mid-dark face; top is lit
# (lighter); right side sits in shadow (darker).
FRONT_TOP = (0x23, 0x27, 0x30)     # #232730
FRONT_BOT = (0x14, 0x16, 0x1b)     # #14161b
TOP_FACE_FAR = (0x2a, 0x2d, 0x36)  # #2a2d36
TOP_FACE_NEAR = (0x33, 0x37, 0x42) # #333742  (front edge of top, more lit)
SIDE_FACE = (0x0e, 0x10, 0x14)     # #0e1014  (shadowed)

EDGE_LIGHT = (0x46, 0x4c, 0x59)    # crisp lit edge highlight
EDGE_DARK = (0x08, 0x09, 0x0c)     # seam between faces

# The glossy blue "Z"
Z_TOP = (0x4a, 0xb2, 0xff)         # #4ab2ff (gloss top)
Z_BOT = (0x1e, 0x7f, 0xff)         # #1e7fff (deep blue bottom)
Z_GLOSS = (0xcf, 0xe9, 0xff)       # near-white gloss band

# Per-state under-glow colors.  None of these touch the box or the Z.
GLOW_COLORS = {
    "icon": (0x2b, 0x9c, 0xff),      # signature electric blue
    "running": (0x22, 0xc5, 0x5e),   # green  #22c55e
    "starting": (0xf5, 0x9e, 0x0b),  # amber  #f59e0b
    "stopped": (0x7f, 0x4a, 0x4a),   # muted dim red -> reads as "off"
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def vertical_gradient(w, h, top, bottom):
    """RGB image with a smooth vertical gradient (top->bottom)."""
    col = Image.new("RGB", (1, h))
    px = col.load()
    for y in range(h):
        t = y / max(h - 1, 1)
        px[0, y] = _lerp(top, bottom, t)
    return col.resize((w, h))


def load_bold_font(px):
    """Heaviest available sans-serif so the Z stays legible at 16px."""
    candidates = (
        "ariblk.ttf",     # Arial Black (heaviest, best for tiny sizes)
        "segoeuib.ttf",   # Segoe UI Bold
        "arialbd.ttf",    # Arial Bold
        "calibrib.ttf",   # Calibri Bold
        "DejaVuSans-Bold.ttf",
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, px), name
        except OSError:
            continue
    return ImageFont.load_default(), "default"


# ---------------------------------------------------------------------------
# Box geometry  (computed on the supersampled canvas)
# ---------------------------------------------------------------------------
def box_geometry():
    """Return geometry dict for the 3D box on the R x R canvas.

    The front face is an axis-aligned rectangle (faces the viewer) so it can
    carry a clean rounded-corner rectangle + the flat Z. Depth is added by
    projecting the top and right faces with an up-right offset vector.
    """
    # Front face size, generous so the Z dominates -> readable when tiny.
    fw = int(R * 0.560)
    fh = int(R * 0.545)
    # Depth offset (up and to the right) -> isometric-ish slight angle.
    dx = int(R * 0.150)
    dy = int(R * 0.112)

    # Tentative front-face top-left; we will recentre afterwards.
    fl, ft = 0, 0
    fr, fb = fl + fw, ft + fh

    # Corners of the front face.
    FTL = (fl, ft)
    FTR = (fr, ft)
    FBL = (fl, fb)
    FBR = (fr, fb)
    # Back-shifted corners (depth).
    d = (dx, -dy)
    BTL = (FTL[0] + d[0], FTL[1] + d[1])
    BTR = (FTR[0] + d[0], FTR[1] + d[1])
    BBR = (FBR[0] + d[0], FBR[1] + d[1])

    # Whole silhouette bounds.
    xs = [FTL[0], FTR[0], FBL[0], FBR[0], BTL[0], BTR[0], BBR[0]]
    ys = [FTL[1], FTR[1], FBL[1], FBR[1], BTL[1], BTR[1], BBR[1]]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    bw = maxx - minx
    bh = maxy - miny

    # Centre horizontally; bias slightly upward to leave room for the glow.
    ox = (R - bw) / 2 - minx
    oy = (R - bh) / 2 - miny - int(R * 0.045)

    def shift(p):
        return (p[0] + ox, p[1] + oy)

    FTL, FTR, FBL, FBR = shift(FTL), shift(FTR), shift(FBL), shift(FBR)
    BTL, BTR, BBR = shift(BTL), shift(BTR), shift(BBR)

    return {
        "FTL": FTL, "FTR": FTR, "FBL": FBL, "FBR": FBR,
        "BTL": BTL, "BTR": BTR, "BBR": BBR,
        "front_rect": (FTL[0], FTL[1], FBR[0], FBR[1]),
        "radius": int(min(fw, fh) * 0.055),
    }


# ---------------------------------------------------------------------------
# Box rendering
# ---------------------------------------------------------------------------
def render_box(geo):
    """Render the dark 3D box (no glow, no Z) onto an R x R RGBA image."""
    img = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    FTL, FTR, FBR = geo["FTL"], geo["FTR"], geo["FBR"]
    BTL, BTR, BBR = geo["BTL"], geo["BTR"], geo["BBR"]
    rad = geo["radius"]

    # --- Top face (lit) -------------------------------------------------
    top_poly = [FTL, FTR, BTR, BTL]
    # Gradient across the top face: lighter near the front edge.
    txmin = min(p[0] for p in top_poly)
    txmax = max(p[0] for p in top_poly)
    tymin = min(p[1] for p in top_poly)
    tymax = max(p[1] for p in top_poly)
    tw, th = int(txmax - txmin), int(tymax - tymin)
    if tw > 0 and th > 0:
        top_grad = vertical_gradient(tw, th, TOP_FACE_FAR, TOP_FACE_NEAR)
        top_mask = Image.new("L", (R, R), 0)
        ImageDraw.Draw(top_mask).polygon(top_poly, fill=255)
        top_rgba = Image.new("RGBA", (R, R), (0, 0, 0, 0))
        top_rgba.paste(top_grad, (int(txmin), int(tymin)))
        img.paste(top_rgba, (0, 0), top_mask)

    # --- Right side face (shadowed) ------------------------------------
    side_poly = [FTR, BTR, BBR, FBR]
    draw.polygon(side_poly, fill=SIDE_FACE + (255,))

    # --- Front face (focal, rounded corners, vertical gradient) --------
    fr_rect = geo["front_rect"]
    fw = int(fr_rect[2] - fr_rect[0])
    fh = int(fr_rect[3] - fr_rect[1])
    front_grad = vertical_gradient(fw, fh, FRONT_TOP, FRONT_BOT)
    front_mask = Image.new("L", (R, R), 0)
    ImageDraw.Draw(front_mask).rounded_rectangle(fr_rect, radius=rad, fill=255)
    front_rgba = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    front_rgba.paste(front_grad, (int(fr_rect[0]), int(fr_rect[1])))
    img.paste(front_rgba, (0, 0), front_mask)

    # --- Edge definition ------------------------------------------------
    lw = max(2, int(R * 0.0016))
    # Lit highlights along the top edges of the top face.
    draw.line([BTL, BTR], fill=EDGE_LIGHT + (255,), width=lw)
    draw.line([FTL, BTL], fill=EDGE_LIGHT + (220,), width=lw)
    draw.line([FTR, BTR], fill=EDGE_LIGHT + (160,), width=lw)
    # Seam between top and front (front top edge).
    draw.line([FTL, FTR], fill=EDGE_DARK + (180,), width=lw)
    # Seam between front and side (shared vertical edge).
    draw.line([FTR, FBR], fill=EDGE_DARK + (200,), width=lw)

    return img


# ---------------------------------------------------------------------------
# Glossy blue "Z"
# ---------------------------------------------------------------------------
def render_z(geo):
    """Render the glossy electric-blue Z, centred on the front face."""
    fr_rect = geo["front_rect"]
    fcx = (fr_rect[0] + fr_rect[2]) / 2
    fcy = (fr_rect[1] + fr_rect[3]) / 2
    fh = fr_rect[3] - fr_rect[1]

    # Size the Z to fill ~66% of the front-face height.
    font_px = int(fh * 0.66)
    font, font_name = load_bold_font(font_px)

    # 1) Z alpha mask -----------------------------------------------------
    z_mask = Image.new("L", (R, R), 0)
    md = ImageDraw.Draw(z_mask)
    bbox = md.textbbox((0, 0), "Z", font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = fcx - tw / 2 - bbox[0]
    ty = fcy - th / 2 - bbox[1]
    md.text((tx, ty), "Z", font=font, fill=255)

    # 2) Blue gradient body ----------------------------------------------
    grad = vertical_gradient(R, R, Z_TOP, Z_BOT).convert("RGBA")
    z_layer = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    z_layer.paste(grad, (0, 0), z_mask)

    # 3) Gloss band on the upper half ------------------------------------
    # Limit gloss to roughly the upper 55% of the Z, fading down.
    gloss_alpha = Image.new("L", (R, R), 0)
    ga = gloss_alpha.load()
    y0 = int(fr_rect[1])
    y1 = int(fr_rect[3])
    span = max(y1 - y0, 1)
    for y in range(y0, y1):
        t = (y - y0) / span
        # strong at top, gone by ~55%
        v = max(0.0, 1.0 - t / 0.55)
        val = int(150 * v)
        if val:
            for x in range(R):
                ga[x, y] = val
    # Intersect gloss with the Z shape.
    gloss_in_z = Image.composite(gloss_alpha, Image.new("L", (R, R), 0), z_mask)
    gloss_rgba = Image.new("RGBA", (R, R), Z_GLOSS + (0,))
    gloss_rgba.putalpha(gloss_in_z)
    z_layer = Image.alpha_composite(z_layer, gloss_rgba)

    # 4) Soft blue halo around the Z (lit-on-face look) -------------------
    halo_mask = z_mask.filter(ImageFilter.GaussianBlur(R * 0.010))
    halo = Image.new("RGBA", (R, R), Z_TOP + (0,))
    # scale halo alpha down so it is a subtle bloom
    halo_alpha = halo_mask.point(lambda v: int(v * 0.45))
    halo.putalpha(halo_alpha)

    return halo, z_layer, font_name


# ---------------------------------------------------------------------------
# Under-glow
# ---------------------------------------------------------------------------
def render_glow(geo, rgb):
    """Diffuse radial glow under/around the box (smooth, no banding)."""
    # Build at quarter res for speed; blur gives a clean radial falloff.
    g = R // 2
    layer = Image.new("L", (g, g), 0)
    gd = ImageDraw.Draw(layer)

    # Centre the glow just below the box's vertical centre.
    fr = geo["front_rect"]
    cx = ((fr[0] + fr[2]) / 2) / 2
    cy = (fr[3] - (fr[3] - fr[1]) * 0.12) / 2  # near the box base
    rw = (fr[2] - fr[0]) * 0.62 / 2
    rh = (fr[3] - fr[1]) * 0.42 / 2
    gd.ellipse([cx - rw, cy - rh, cx + rw, cy + rh], fill=255)
    layer = layer.filter(ImageFilter.GaussianBlur(g * 0.085))
    layer = layer.resize((R, R), Image.BICUBIC)

    glow = Image.new("RGBA", (R, R), rgb + (0,))
    # Cap peak alpha so the glow stays a soft under-light, not a fill.
    glow.putalpha(layer.point(lambda v: int(v * 0.85)))
    return glow


# ---------------------------------------------------------------------------
# Compose one full master (RENDER res) for a given glow color
# ---------------------------------------------------------------------------
def compose_master(geo, box, halo, z_layer, glow_rgb, font_name):
    canvas = Image.new("RGBA", (R, R), (0, 0, 0, 0))
    glow = render_glow(geo, glow_rgb)
    canvas = Image.alpha_composite(canvas, glow)      # glow behind
    canvas = Image.alpha_composite(canvas, box)       # the box
    canvas = Image.alpha_composite(canvas, halo)      # Z bloom on face
    canvas = Image.alpha_composite(canvas, z_layer)   # crisp Z on top
    # Downscale supersampled render -> 1024 master with LANCZOS.
    return canvas.resize((MASTER, MASTER), Image.LANCZOS)


def save_ico(master, path):
    """Save a multi-resolution .ico, each frame LANCZOS-downscaled.

    Pillow's ICO saver drops any requested size LARGER than the base image,
    so the base must be the LARGEST frame (256). Each size is provided as an
    explicit LANCZOS-downscaled frame via append_images so Pillow uses our
    high-quality downscale instead of its own internal resize.
    """
    frames = [master.resize((s, s), Image.LANCZOS) for s in ICON_SIZES]
    base = frames[-1]  # 256 (largest) -> keeps every smaller size
    base.save(
        path,
        format="ICO",
        sizes=[(s, s) for s in ICON_SIZES],
        append_images=frames[:-1],
    )


def build():
    ASSETS.mkdir(parents=True, exist_ok=True)
    geo = box_geometry()

    # The box + Z are identical across all variants -> render once.
    box = render_box(geo)
    halo, z_layer, font_name = render_z(geo)
    print(f"[font] using: {font_name}")

    written = []
    masters = {}
    for state, glow_rgb in GLOW_COLORS.items():
        master = compose_master(geo, box, halo, z_layer, glow_rgb, font_name)
        masters[state] = master

        if state == "icon":
            ico_path = ASSETS / "icon.ico"
            png_path = ASSETS / "icon.png"
            master.save(ASSETS / "icon_master.png", format="PNG")
            written.append("icon_master.png")
        else:
            ico_path = ASSETS / f"icon_{state}.ico"
            png_path = ASSETS / f"icon_{state}.png"

        save_ico(master, ico_path)
        master.resize((256, 256), Image.LANCZOS).save(png_path, format="PNG")
        written.append(ico_path.name)
        written.append(png_path.name)
        print(f"[ok] {state:9s} -> {ico_path.name}, {png_path.name}")

    return written


if __name__ == "__main__":
    files = build()
    print("\nWrote files:")
    for f in files:
        print("  ", f)
