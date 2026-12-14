"""A view of the model's internals: where does LLaVA 'look' when it answers?

LLaVA-1.5 turns the image into 24 x 24 = 576 visual tokens (CLIP ViT-L/14 at 336 px,
patches of 14 px) and puts them into the language model's input sequence in place of
the <image> token. We run one forward pass over prompt + answer with
output_attentions=True and average the attention that the *answer* tokens pay to the
576 image tokens (over heads and over the chosen layers). Reshaped to 24 x 24, that is
a heat map over the image.

Caveat for the report: attention is not a faithful explanation of a model's decision,
it only shows where information is read from. Treat the maps as a debugging aid.
"""
import numpy as np
from PIL import Image

from .model import ask, build_prompt

GRID = 24          # 336 / 14
N_IMG_TOKENS = GRID * GRID


def _set_attn(model, impl):
    """Switch attention implementation at run time (sdpa cannot return attention weights)."""
    prev = getattr(model.config, "_attn_implementation", None)
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation(impl)
            return prev
        except Exception:
            pass
    for cfg in [model.config, getattr(model.config, "text_config", None), getattr(model.config, "vision_config", None)]:
        if cfg is not None:
            try:
                cfg._attn_implementation = impl
            except Exception:
                pass
    for sub in ("language_model", "model"):
        m = getattr(model, sub, None)
        if m is not None and hasattr(m, "config"):
            try:
                m.config._attn_implementation = impl
            except Exception:
                pass
    return prev


def image_token_id(model, processor):
    for name in ("image_token_id", "image_token_index"):
        v = getattr(model.config, name, None)
        if v is not None:
            return v
    return processor.tokenizer.convert_tokens_to_ids("<image>")


def processed_view(image, size=336):
    """The part of the image the model actually sees (shortest side -> 336, centre crop)."""
    im = image.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def attention_map(model, processor, image, question, answer=None, layers="all", max_new_tokens=40):
    """Returns dict(answer, heatmap[24x24], image_share_per_layer[list], n_image_tokens)."""
    import torch
    if answer is None:
        answer = ask(model, processor, image, question, max_new_tokens=max_new_tokens)
    prompt = build_prompt(processor, question)
    img = image.convert("RGB")
    p_ids = processor(images=img, text=prompt, return_tensors="pt")["input_ids"]
    inputs = processor(images=img, text=prompt + " " + answer, return_tensors="pt")
    inputs = {k: (v.to(model.device, torch.float16) if v.dtype.is_floating_point else v.to(model.device))
              for k, v in inputs.items()}
    ids = inputs["input_ids"][0]
    img_pos = (ids == image_token_id(model, processor)).nonzero().flatten()
    if len(img_pos) != N_IMG_TOKENS:
        raise RuntimeError(
            f"Found {len(img_pos)} image tokens in the input, expected {N_IMG_TOKENS}. "
            "Your transformers version does not expand <image> into 576 tokens; "
            "upgrade with: pip install -U 'transformers>=4.48'")
    start = p_ids.shape[1]
    ans_pos = torch.arange(start, ids.shape[0], device=ids.device)
    if len(ans_pos) == 0:
        raise RuntimeError("Empty answer, nothing to attribute.")

    prev = _set_attn(model, "eager")
    try:
        with torch.inference_mode():
            out = model(**inputs, output_attentions=True)
    finally:
        if prev:
            _set_attn(model, prev)
    atts = out.attentions
    if atts is None or atts[0] is None:
        raise RuntimeError("Model returned no attention weights. Reload it with "
                           "load_llava(attn='eager') and try again.")
    n_layers = len(atts)
    sel = {"all": range(n_layers), "early": range(0, n_layers // 3),
           "middle": range(n_layers // 3, 2 * n_layers // 3), "late": range(2 * n_layers // 3, n_layers)}[layers]
    share, maps = [], []
    for li, a in enumerate(atts):
        a = a[0].float()                       # heads x L x L
        rows = a[:, ans_pos, :].mean(0)        # answer tokens x L (mean over heads)
        to_img = rows[:, img_pos]              # answer tokens x 576
        share.append(float(to_img.sum(-1).mean().item()))   # share of attention that goes to the image
        if li in sel:
            maps.append(to_img.mean(0).cpu().numpy())
    m = np.mean(maps, axis=0).reshape(GRID, GRID)
    return dict(answer=answer, heatmap=m, image_share_per_layer=share, n_image_tokens=int(len(img_pos)))


def overlay(image, heatmap, alpha=0.55, cmap="jet"):
    """Heat map on top of the processed (336 x 336) view of the image."""
    import matplotlib
    base = processed_view(image)
    h = heatmap.astype("float32")
    hi = np.percentile(h, 99)            # a few 'sink' tokens soak up attention; clip them
    h = np.clip(h, h.min(), hi)
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    colored = (matplotlib.colormaps[cmap](h)[..., :3] * 255).astype("uint8")
    heat = Image.fromarray(colored).resize(base.size, Image.BILINEAR)
    return Image.blend(base, heat, alpha)
