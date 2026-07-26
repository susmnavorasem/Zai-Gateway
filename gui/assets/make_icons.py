from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parent
PALETTE = {
    "running": ((34, 197, 94), (21, 128, 61), (255, 255, 255)),
    "stopped": ((239, 68, 68), (153, 27, 27), (255, 255, 255)),
    "starting": ((234, 179, 8), (161, 98, 7), (30, 30, 30)),
    "icon": ((59, 130, 246), (29, 78, 216), (255, 255, 255)),
}
SIZES = [16, 24, 32, 48, 64, 128, 256]


def _font(px):
    for n in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(n, px)
        except OSError:
            continue
    return ImageFont.load_default()


def _grad(size, top, bottom):
    g = Image.new("RGB", (1, size))
    for y in range(size):
        t = y / max(size - 1, 1)
        g.putpixel((0, y), tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))
    return g.resize((size, size))


def _mask(size, rr=0.22):
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * rr), fill=255)
    return m


def _render(size, top, bottom, glyph):
    base = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    base.paste(_grad(size, top, bottom).convert("RGBA"), (0, 0), _mask(size))
    d = ImageDraw.Draw(base)
    f = _font(int(size * 0.62))
    text = "Z"
    try:
        b = d.textbbox((0, 0), text, font=f)
        tw, th = b[2] - b[0], b[3] - b[1]
        pos = ((size - tw) / 2 - b[0], (size - th) / 2 - b[1])
    except Exception:
        pos = (size * 0.28, size * 0.12)
    if size >= 24:
        d.text((pos[0] + 1, pos[1] + 1), text, font=f, fill=(0, 0, 0, 90))
    d.text(pos, text, font=f, fill=glyph)
    return base


def build():
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = []
    for st, (top, bottom, glyph) in PALETTE.items():
        frames = [_render(s, top, bottom, glyph) for s in SIZES]
        name = "icon.ico" if st == "icon" else f"icon_{st}.ico"
        p = ASSETS / name
        frames[0].save(
            p, format="ICO", sizes=[(s, s) for s in SIZES], append_images=frames[1:]
        )
        frames[-1].save(ASSETS / f"{p.stem}.png", format="PNG")
        out.append(p)
    return out


if __name__ == "__main__":
    for p in build():
        print("wrote", p.name)
