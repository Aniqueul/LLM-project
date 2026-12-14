"""Procedural drawing of hands, faces and simple scenes with PIL.

Everything is drawn from shapes, so every image comes with exact ground truth
(which gesture, which expression, which objects and how many, what text).
"""
import math
import os
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

S = 512  # canvas size

SKIN_TONES = [(255, 219, 172), (241, 194, 125), (224, 172, 105), (198, 134, 66), (141, 85, 36), (92, 58, 33)]
SLEEVES = [(52, 101, 164), (204, 0, 0), (78, 154, 6), (117, 80, 123), (40, 40, 40), (230, 230, 230)]
BACKGROUNDS = [(236, 240, 241), (214, 234, 248), (232, 218, 239), (253, 235, 208), (213, 245, 227), (250, 250, 250)]
HAIR = [(30, 20, 10), (80, 50, 20), (150, 100, 40), (20, 20, 20), (200, 160, 80), (120, 120, 120)]


def darker(c, f=0.7):
    return tuple(max(0, int(v * f)) for v in c[:3])


def font_path():
    """A font that has Latin and Arabic-script (Urdu) glyphs.
    matplotlib always ships DejaVuSans, so this works on Colab too."""
    try:
        import matplotlib
        p = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans-Bold.ttf")
        if os.path.exists(p):
            return p
    except Exception:
        pass
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]:
        if os.path.exists(p):
            return p
    return None


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def urdu_font_path():
    """GNU FreeSerif Bold covers every Urdu letter (DejaVu lacks ہ and ے).
    It is bundled in assets/fonts (GPLv3 + font exception, see assets/fonts/README.md)."""
    for p in [os.path.join(REPO_ROOT, "assets", "fonts", "FreeSerifBold.ttf"),
              "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf"]:
        if os.path.exists(p):
            return p
    return None


def is_urdu(text):
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def get_font(size, urdu=False):
    p = (urdu_font_path() if urdu else None) or font_path()
    if p is None:
        return ImageFont.load_default()
    try:
        # RAQM layout shapes Arabic script (joins letters, right-to-left)
        return ImageFont.truetype(p, size, layout_engine=ImageFont.Layout.RAQM)
    except Exception:
        return ImageFont.truetype(p, size)


# ---------------------------------------------------------------- primitives
def capsule(d, p0, p1, w, fill, outline, ow=3):
    """Thick line with round ends (a finger)."""
    d.line([p0, p1], fill=outline, width=int(w + 2 * ow))
    r = w / 2 + ow
    for (x, y) in (p0, p1):
        d.ellipse([x - r, y - r, x + r, y + r], fill=outline)
    d.line([p0, p1], fill=fill, width=int(w))
    r = w / 2
    for (x, y) in (p0, p1):
        d.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def polar(p, angle_deg, length):
    """Point at `length` from p; angle 0 = straight up, positive = clockwise."""
    a = math.radians(angle_deg)
    return (p[0] + length * math.sin(a), p[1] - length * math.cos(a))


# ---------------------------------------------------------------- hands
# finger order: index, middle, ring, pinky
FINGER_LEN = [118, 132, 122, 96]
FINGER_X = [-52, -17, 18, 52]

GESTURE_SPEC = {
    #            fingers extended (index, middle, ring, pinky), thumb mode, final rotation
    "open_palm":   dict(ext=[1, 1, 1, 1], spread=[-14, -4, 5, 15], thumb="out", rot=0),
    "fist":        dict(ext=[0, 0, 0, 0], spread=[0, 0, 0, 0], thumb="across", rot=0),
    "point":       dict(ext=[1, 0, 0, 0], spread=[0, 0, 0, 0], thumb="across", rot=0),
    "victory":     dict(ext=[1, 1, 0, 0], spread=[-13, 10, 0, 0], thumb="across", rot=0),
    "rock":        dict(ext=[1, 0, 0, 1], spread=[-6, 0, 0, 8], thumb="across", rot=0),
    # thumb "side" sticks out to the left; after rotating the hand 90 deg clockwise
    # (rot=-90) it points up, after rotating counter-clockwise (rot=90) it points down
    "finger_gun":  dict(ext=[1, 0, 0, 0], spread=[0, 0, 0, 0], thumb="side", rot=-90),
    "thumbs_up":   dict(ext=[0, 0, 0, 0], spread=[0, 0, 0, 0], thumb="side_long", rot=-90),
    "thumbs_down": dict(ext=[0, 0, 0, 0], spread=[0, 0, 0, 0], thumb="side_long", rot=90),
}


def draw_hand_layer(gesture, skin, sleeve):
    """Draw an upright right hand (palm facing viewer, wrist at bottom) on a
    transparent layer, then rotate it according to the gesture."""
    spec = GESTURE_SPEC[gesture]
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ol = darker(skin, 0.62)
    cx, cy = S // 2, 300            # palm centre
    pw, ph = 150, 150               # palm size
    top = cy - ph // 2

    # forearm + sleeve
    d.rectangle([cx - 52, cy + 40, cx + 52, S + 60], fill=skin, outline=ol, width=3)
    d.rectangle([cx - 66, cy + 120, cx + 66, S + 60], fill=sleeve, outline=darker(sleeve), width=3)

    thumb_base = (cx - pw // 2 + 14, cy + 22)
    # thumb drawn before palm when it sticks out, so the palm overlaps its base
    if spec["thumb"] == "out":
        capsule(d, thumb_base, polar(thumb_base, -55, 96), 36, skin, ol)
    elif spec["thumb"] == "side":
        tb = (cx - pw // 2 + 20, top + 45)
        capsule(d, tb, polar(tb, -80, 95), 36, skin, ol)
    elif spec["thumb"] == "side_long":
        tb = (cx - pw // 2 + 22, top + 40)
        capsule(d, tb, polar(tb, -88, 115), 40, skin, ol)

    # palm
    d.rounded_rectangle([cx - pw // 2, top, cx + pw // 2, cy + ph // 2], radius=40, fill=skin, outline=ol, width=3)

    # fingers
    for i in range(4):
        base = (cx + FINGER_X[i], top + 18)
        if spec["ext"][i]:
            tip = polar(base, spec["spread"][i], FINGER_LEN[i])
            capsule(d, base, tip, 32, skin, ol)
            # knuckle crease
            mid = polar(base, spec["spread"][i], FINGER_LEN[i] * 0.55)
            d.arc([mid[0] - 10, mid[1] - 4, mid[0] + 10, mid[1] + 4], 200, 340, fill=ol, width=2)
        else:
            # folded finger: short rounded bump over the top of the palm
            capsule(d, (base[0], base[1] - 4), (base[0], base[1] + 26), 33, skin, ol)
            d.line([(base[0] - 13, base[1] + 30), (base[0] + 13, base[1] + 30)], fill=ol, width=2)

    if spec["thumb"] == "across":
        a = (cx - pw // 2 + 6, cy + 10)
        b = (cx + 18, cy - 8)
        capsule(d, a, b, 34, skin, ol)

    # palm line
    d.arc([cx - 50, cy - 10, cx + 40, cy + 40], 200, 330, fill=ol, width=2)

    if spec["rot"]:
        layer = layer.rotate(spec["rot"], resample=Image.BICUBIC, center=(cx, cy), expand=False)
    return layer


def background(rng, size=S):
    bg = rng.choice(BACKGROUNDS)
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    style = rng.choice(["plain", "stripes", "floor"])
    if style == "stripes":
        c = darker(bg, 0.95)
        for x in range(0, size, 48):
            d.rectangle([x, 0, x + 22, size], fill=c)
    elif style == "floor":
        d.rectangle([0, int(size * 0.78), size, size], fill=darker(bg, 0.85))
    return img, style


def make_gesture_image(gesture, rng, skin=None, mirror=None, tilt=None, scale=None):
    skin = skin or rng.choice(SKIN_TONES)
    sleeve = rng.choice(SLEEVES)
    mirror = rng.random() < 0.5 if mirror is None else mirror
    tilt = rng.uniform(-15, 15) if tilt is None else tilt
    scale = rng.uniform(0.85, 1.0) if scale is None else scale

    hand = draw_hand_layer(gesture, skin, sleeve)
    if mirror:
        hand = hand.transpose(Image.FLIP_LEFT_RIGHT)
    hand = hand.rotate(tilt, resample=Image.BICUBIC, center=(S // 2, S // 2))
    if scale != 1.0:
        n = int(S * scale)
        hand = hand.resize((n, n), Image.LANCZOS)
    img, bgstyle = background(rng)
    off = ((S - hand.width) // 2 + rng.randint(-20, 20), (S - hand.height) // 2 + rng.randint(-10, 30))
    img.paste(hand, off, hand)
    attrs = dict(skin=SKIN_TONES.index(skin), hand="left" if mirror else "right",
                 tilt=round(tilt, 1), scale=round(scale, 2), background=bgstyle)
    return img, attrs


# ---------------------------------------------------------------- faces
def _curve(cx, cy, w, h, n=24):
    """Parabola through (cx-w/2, cy), (cx, cy+h), (cx+w/2, cy). h>0 smiles."""
    pts = []
    for i in range(n + 1):
        t = -1 + 2 * i / n
        pts.append((cx + t * w / 2, cy + h * (1 - t * t)))
    return pts


def draw_face(d, cx, cy, expr, skin, hair, glasses=False, r=150):
    ol = darker(skin, 0.6)
    # hair back
    d.ellipse([cx - r - 8, cy - r * 1.15 - 10, cx + r + 8, cy + r * 0.6], fill=hair)
    # ears
    for sx in (-1, 1):
        d.ellipse([cx + sx * r - 22, cy - 25, cx + sx * r + 22, cy + 35], fill=skin, outline=ol, width=3)
    # head
    d.ellipse([cx - r, cy - r * 1.12, cx + r, cy + r * 1.05], fill=skin, outline=ol, width=3)
    # fringe
    d.chord([cx - r + 5, cy - r * 1.15, cx + r - 5, cy - r * 0.25], 180, 360, fill=hair)

    ey = cy - 18
    ex = 56
    eye_r = {"surprised": 22}.get(expr, 15)
    for sx in (-1, 1):
        x = cx + sx * ex
        if expr == "happy":
            # smiling (crescent) eyes
            d.arc([x - 20, ey - 14, x + 20, ey + 16], 200, 340, fill=(30, 30, 30), width=6)
        else:
            d.ellipse([x - eye_r - 6, ey - eye_r - 2, x + eye_r + 6, ey + eye_r + 2], fill="white", outline=ol, width=2)
            pr = 9 if expr != "surprised" else 8
            d.ellipse([x - pr, ey - pr + 2, x + pr, ey + pr + 2], fill=(35, 25, 20))

    # eyebrows: (inner end y offset, outer end y offset) relative to brow base
    by = ey - 42
    if expr == "angry":
        brows = {-1: (12, -10), 1: (12, -10)}       # inner ends pulled down -> V
    elif expr == "sad":
        brows = {-1: (-12, 6), 1: (-12, 6)}         # inner ends raised
    elif expr == "surprised":
        brows = {-1: (-16, -14), 1: (-16, -14)}     # both raised high
    elif expr == "confused":
        brows = {-1: (0, 2), 1: (-14, -22)}         # one raised
    else:
        brows = {-1: (0, 0), 1: (0, 0)}
    for sx in (-1, 1):
        inner = (cx + sx * 22, by + brows[sx][0])
        outer = (cx + sx * 84, by + brows[sx][1])
        d.line([inner, outer], fill=darker(hair, 0.8) if hair != (20, 20, 20) else (10, 10, 10), width=9)

    if glasses:
        for sx in (-1, 1):
            x = cx + sx * ex
            d.rounded_rectangle([x - 34, ey - 26, x + 34, ey + 26], radius=12, outline=(30, 30, 30), width=5)
        d.line([(cx - 22, ey - 4), (cx + 22, ey - 4)], fill=(30, 30, 30), width=5)

    # nose
    d.line([(cx, cy + 5), (cx - 10, cy + 40), (cx + 6, cy + 42)], fill=ol, width=3)

    my = cy + 82
    mouth_col = (150, 40, 40)
    if expr == "happy":
        pts = _curve(cx, my - 12, 120, 34)
        d.polygon(pts, fill=mouth_col, outline=(90, 20, 20))
        d.line(pts[:1] + pts[-1:], fill=(90, 20, 20), width=3)
        d.ellipse([cx - r * 0.75, cy + 20, cx - r * 0.45, cy + 45], fill=(255, 150, 150))
        d.ellipse([cx + r * 0.45, cy + 20, cx + r * 0.75, cy + 45], fill=(255, 150, 150))
    elif expr == "sad":
        d.line(_curve(cx, my + 10, 100, -26), fill=(90, 20, 20), width=7, joint="curve")
        tx = cx + ex + 14
        d.polygon([(tx, ey + 22), (tx - 8, ey + 44), (tx + 8, ey + 44)], fill=(120, 180, 255))
        d.ellipse([tx - 8, ey + 36, tx + 8, ey + 52], fill=(120, 180, 255))
    elif expr == "angry":
        d.line(_curve(cx, my + 6, 90, -12), fill=(90, 20, 20), width=8, joint="curve")
    elif expr == "surprised":
        d.ellipse([cx - 22, my - 22, cx + 22, my + 30], fill=(90, 20, 20))
    elif expr == "confused":
        pts = [(cx - 45, my + 4), (cx - 20, my - 6), (cx + 5, my + 6), (cx + 30, my - 4), (cx + 48, my - 12)]
        d.line(pts, fill=(90, 20, 20), width=7, joint="curve")
    else:  # neutral
        d.line([(cx - 42, my), (cx + 42, my)], fill=(90, 20, 20), width=7)


def make_face_image(expr, rng, skin=None):
    skin = skin or rng.choice(SKIN_TONES)
    hair = rng.choice(HAIR)
    glasses = rng.random() < 0.3
    img, bgstyle = background(rng)
    d = ImageDraw.Draw(img)
    # shoulders
    shirt = rng.choice(SLEEVES)
    d.chord([S // 2 - 210, 420, S // 2 + 210, 700], 180, 360, fill=shirt, outline=darker(shirt), width=3)
    d.rectangle([S // 2 - 35, 380, S // 2 + 35, 440], fill=skin)
    cx = S // 2 + rng.randint(-15, 15)
    draw_face(d, cx, 235, expr, skin, hair, glasses)
    attrs = dict(skin=SKIN_TONES.index(skin), glasses=glasses, background=bgstyle)
    return img, attrs


def make_combo_image(gesture, expr, rng):
    """An 'avatar card': a person with an expression raising one hand in a gesture.
    Mirrors what a VR agent does: face expression + hand gesture at the same time."""
    skin = rng.choice(SKIN_TONES)
    img, bgstyle = background(rng)
    d = ImageDraw.Draw(img)
    shirt = rng.choice(SLEEVES)
    d.chord([40, 430, 380, 700], 180, 360, fill=shirt, outline=darker(shirt), width=3)
    d.rectangle([180, 390, 240, 450], fill=skin)
    face_layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw_face(ImageDraw.Draw(face_layer), 210, 245, expr, skin, rng.choice(HAIR), rng.random() < 0.25, r=125)
    img.paste(face_layer, (0, 0), face_layer)
    hand = draw_hand_layer(gesture, skin, shirt).resize((300, 300), Image.LANCZOS)
    img.paste(hand, (S - 300 - 5, 150), hand)
    return img, dict(skin=SKIN_TONES.index(skin), background=bgstyle)


# ---------------------------------------------------------------- scene objects
def obj_tree(d, x, y, s):
    d.rectangle([x - 8 * s, y - 50 * s, x + 8 * s, y], fill=(110, 70, 30), outline=(70, 40, 10), width=2)
    d.ellipse([x - 38 * s, y - 120 * s, x + 38 * s, y - 40 * s], fill=(50, 150, 50), outline=(20, 90, 20), width=3)


def obj_house(d, x, y, s):
    w, h = 90 * s, 70 * s
    d.rectangle([x - w / 2, y - h, x + w / 2, y], fill=(230, 200, 150), outline=(120, 90, 50), width=3)
    d.polygon([(x - w / 2 - 10 * s, y - h), (x + w / 2 + 10 * s, y - h), (x, y - h - 50 * s)],
              fill=(180, 50, 40), outline=(110, 30, 20))
    d.rectangle([x - 12 * s, y - 38 * s, x + 12 * s, y], fill=(120, 70, 30))
    d.rectangle([x + 18 * s, y - 55 * s, x + 38 * s, y - 35 * s], fill=(170, 220, 255), outline=(90, 90, 90), width=2)


def obj_car(d, x, y, s):
    col = random.choice([(200, 30, 30), (30, 80, 200), (240, 200, 30), (40, 160, 80)])
    d.rounded_rectangle([x - 55 * s, y - 35 * s, x + 55 * s, y - 10 * s], radius=8, fill=col, outline=darker(col), width=2)
    d.polygon([(x - 30 * s, y - 35 * s), (x - 18 * s, y - 58 * s), (x + 20 * s, y - 58 * s), (x + 35 * s, y - 35 * s)],
              fill=col, outline=darker(col))
    d.polygon([(x - 22 * s, y - 37 * s), (x - 14 * s, y - 53 * s), (x + 16 * s, y - 53 * s), (x + 27 * s, y - 37 * s)],
              fill=(190, 230, 255))
    for wx in (-32, 32):
        d.ellipse([x + (wx - 12) * s, y - 22 * s, x + (wx + 12) * s, y + 2 * s], fill=(30, 30, 30))


def obj_sun(d, x, y, s):
    for k in range(12):
        a = k * math.pi / 6
        d.line([(x + 34 * s * math.cos(a), y + 34 * s * math.sin(a)), (x + 50 * s * math.cos(a), y + 50 * s * math.sin(a))],
               fill=(255, 190, 0), width=4)
    d.ellipse([x - 28 * s, y - 28 * s, x + 28 * s, y + 28 * s], fill=(255, 215, 0), outline=(240, 170, 0), width=3)


def obj_cloud(d, x, y, s):
    for (dx, dy, r) in [(-25, 0, 22), (0, -10, 28), (26, 0, 22), (0, 8, 22)]:
        d.ellipse([x + (dx - r) * s, y + (dy - r) * s, x + (dx + r) * s, y + (dy + r) * s], fill=(255, 255, 255))


def obj_bird(d, x, y, s):
    d.arc([x - 22 * s, y - 10 * s, x, y + 10 * s], 200, 340, fill=(40, 40, 40), width=4)
    d.arc([x, y - 10 * s, x + 22 * s, y + 10 * s], 200, 340, fill=(40, 40, 40), width=4)


def obj_flower(d, x, y, s):
    d.line([(x, y), (x, y - 45 * s)], fill=(40, 140, 40), width=4)
    col = random.choice([(230, 60, 120), (250, 180, 0), (150, 80, 220), (240, 80, 40)])
    for k in range(6):
        a = k * math.pi / 3
        px, py = x + 12 * s * math.cos(a), y - 45 * s + 12 * s * math.sin(a)
        d.ellipse([px - 8 * s, py - 8 * s, px + 8 * s, py + 8 * s], fill=col)
    d.ellipse([x - 6 * s, y - 51 * s, x + 6 * s, y - 39 * s], fill=(255, 230, 0))


def obj_ball(d, x, y, s):
    col = random.choice([(230, 60, 60), (60, 120, 230), (250, 150, 0)])
    d.ellipse([x - 16 * s, y - 32 * s, x + 16 * s, y], fill=col, outline=darker(col), width=2)
    d.arc([x - 16 * s, y - 24 * s, x + 16 * s, y - 8 * s], 0, 180, fill=(255, 255, 255), width=2)


def obj_umbrella(d, x, y, s):
    d.line([(x, y), (x, y - 70 * s)], fill=(60, 60, 60), width=4)
    d.arc([x - 4 * s, y - 8 * s, x + 12 * s, y + 6 * s], 0, 180, fill=(60, 60, 60), width=4)
    col = random.choice([(200, 30, 120), (30, 120, 200), (230, 120, 0)])
    d.pieslice([x - 50 * s, y - 100 * s, x + 50 * s, y - 40 * s], 180, 360, fill=col, outline=darker(col), width=2)


def obj_sign(d, x, y, s, text):
    d.rectangle([x - 4 * s, y - 60 * s, x + 4 * s, y], fill=(100, 70, 40))
    f = get_font(int((40 if is_urdu(text) else 32) * s), urdu=is_urdu(text))
    bbox = d.textbbox((0, 0), text, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    w = max(tw + 24, 80 * s)
    top = y - 60 * s - th - 26
    d.rectangle([x - w / 2, top, x + w / 2, y - 60 * s], fill=(255, 255, 245), outline=(60, 60, 60), width=3)
    d.text((x - tw / 2 - bbox[0], top + 13 - bbox[1]), text, font=f, fill=(20, 20, 120))


def obj_table(d, x, y, s):
    d.rectangle([x - 70 * s, y - 62 * s, x + 70 * s, y - 52 * s], fill=(150, 100, 50), outline=(90, 60, 30), width=2)
    for lx in (-60, 60):
        d.rectangle([x + (lx - 5) * s, y - 52 * s, x + (lx + 5) * s, y], fill=(130, 85, 40))
    return y - 62 * s   # tabletop height


def obj_chair(d, x, y, s):
    col = (160, 90, 40)
    d.rectangle([x - 25 * s, y - 40 * s, x + 25 * s, y - 33 * s], fill=col)
    d.rectangle([x + 18 * s, y - 95 * s, x + 25 * s, y - 33 * s], fill=col)
    d.rectangle([x - 25 * s, y - 95 * s, x + 25 * s, y - 85 * s], fill=col)
    for lx in (-22, 20):
        d.rectangle([x + lx * s, y - 33 * s, x + (lx + 5) * s, y], fill=col)


def obj_cup(d, x, y, s):
    col = random.choice([(255, 255, 255), (200, 60, 60), (60, 120, 200)])
    d.rectangle([x - 12 * s, y - 28 * s, x + 12 * s, y], fill=col, outline=(80, 80, 80), width=2)
    d.arc([x + 6 * s, y - 22 * s, x + 22 * s, y - 6 * s], 270, 90, fill=(80, 80, 80), width=3)


def obj_apple(d, x, y, s):
    d.ellipse([x - 14 * s, y - 27 * s, x + 14 * s, y], fill=(210, 30, 30), outline=(140, 10, 10), width=2)
    d.line([(x, y - 26 * s), (x + 3 * s, y - 34 * s)], fill=(90, 60, 20), width=3)
    d.ellipse([x + 3 * s, y - 36 * s, x + 13 * s, y - 29 * s], fill=(60, 160, 60))


def obj_book(d, x, y, s):
    col = random.choice([(40, 90, 170), (170, 40, 60), (40, 140, 90), (200, 140, 30)])
    d.rectangle([x - 20 * s, y - 12 * s, x + 20 * s, y], fill=col, outline=darker(col), width=2)
    d.line([(x - 16 * s, y - 6 * s), (x + 18 * s, y - 6 * s)], fill=(250, 250, 240), width=2)


def obj_clock(d, x, y, s):
    d.ellipse([x - 28 * s, y - 28 * s, x + 28 * s, y + 28 * s], fill=(255, 255, 255), outline=(40, 40, 40), width=4)
    for k in range(12):
        a = k * math.pi / 6
        d.line([(x + 22 * s * math.cos(a), y + 22 * s * math.sin(a)), (x + 26 * s * math.cos(a), y + 26 * s * math.sin(a))],
               fill=(40, 40, 40), width=2)
    d.line([(x, y), (x, y - 18 * s)], fill=(20, 20, 20), width=3)
    d.line([(x, y), (x + 13 * s, y + 4 * s)], fill=(20, 20, 20), width=3)


def obj_lamp(d, x, y, s):
    d.rectangle([x - 3 * s, y - 100 * s, x + 3 * s, y], fill=(70, 70, 70))
    d.ellipse([x - 18 * s, y - 6 * s, x + 18 * s, y + 4 * s], fill=(70, 70, 70))
    d.polygon([(x - 28 * s, y - 95 * s), (x + 28 * s, y - 95 * s), (x + 16 * s, y - 130 * s), (x - 16 * s, y - 130 * s)],
              fill=(250, 220, 120), outline=(180, 140, 40))


def obj_window(d, x, y, s):
    d.rectangle([x - 40 * s, y - 35 * s, x + 40 * s, y + 35 * s], fill=(170, 215, 255), outline=(120, 90, 60), width=6)
    d.line([(x, y - 35 * s), (x, y + 35 * s)], fill=(120, 90, 60), width=5)
    d.line([(x - 40 * s, y), (x + 40 * s, y)], fill=(120, 90, 60), width=5)


DRAWERS = dict(tree=obj_tree, house=obj_house, car=obj_car, sun=obj_sun, cloud=obj_cloud, bird=obj_bird,
               flower=obj_flower, ball=obj_ball, umbrella=obj_umbrella, table=obj_table, chair=obj_chair,
               cup=obj_cup, apple=obj_apple, book=obj_book, clock=obj_clock, lamp=obj_lamp, window=obj_window)

# objects allowed in each scene type, and countable objects
OUTDOOR = ["tree", "house", "car", "sun", "cloud", "bird", "flower", "ball", "umbrella"]
INDOOR = ["table", "chair", "cup", "apple", "book", "clock", "lamp", "window", "flower", "ball"]
COUNTABLE_OUT = ["tree", "bird", "flower", "ball", "cloud"]
COUNTABLE_IN = ["apple", "cup", "book", "ball", "flower"]
