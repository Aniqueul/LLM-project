"""Gradio demo for CS-417 G5: LLaVA-1.5-7B (4-bit) with English / Urdu questions
and an attention heat map (one view of the model's internals).

Run in Colab (see notebooks/06_Gradio_Demo.ipynb) or locally:
    python app/gradio_app.py
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from g5llava import prompts as P  # noqa: E402
from g5llava.attention import attention_map, overlay  # noqa: E402
from g5llava.model import ask, load_llava  # noqa: E402
from g5llava.parsing import answered_in_urdu, parse_expression, parse_gesture, parse_yes_no  # noqa: E402

PRESETS = {
    "(type your own)": ("", ""),
    "Which gesture? (multiple choice)": (P.gesture_mcq("en"), P.gesture_mcq("ur")),
    "Which expression? (multiple choice)": (P.expr_mcq("en"), P.expr_mcq("ur")),
    "Describe in detail": (P.describe_q("en"), P.describe_q("ur")),
    "What is written on the sign?": (P.text_q("en"), P.text_q("ur")),
    "Is there a dog? (hallucination probe)": (P.pope_yn("en", "dog"), P.pope_yn("ur", "dog")),
}


def build_demo(model=None, processor=None):
    if model is None:
        model, processor = load_llava(attn="eager")

    def fill(preset, lang):
        en, ur = PRESETS[preset]
        return ur if lang.startswith("Urdu") else en

    def run(image, question, lang, show_attn, layers, max_tokens):
        if image is None or not question.strip():
            return "Upload an image and type a question.", None, None, ""
        q = question.strip()
        if lang == "Urdu (answer in Urdu)":
            q += P.ANSWER_IN_URDU
        if show_attn:
            r = attention_map(model, processor, image, q, layers=layers, max_new_tokens=int(max_tokens))
            ans = r["answer"]
            heat = overlay(image, r["heatmap"])
            fig, ax = plt.subplots(figsize=(5, 2.4))
            ax.plot(r["image_share_per_layer"], marker=".")
            ax.set_xlabel("layer")
            ax.set_ylabel("attention on image")
            ax.set_ylim(0, 1)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
        else:
            ans = ask(model, processor, image, q, max_new_tokens=int(max_tokens))
            heat, fig = None, None
        g, e, yn = parse_gesture(ans)[0], parse_expression(ans)[0], parse_yes_no(ans)
        info = (f"**Parsed** - gesture: `{g}` - expression: `{e}` - yes/no: `{yn}` - "
                f"answer language: {'Urdu' if answered_in_urdu(ans) else 'English/other'}\n\n"
                f"**Prompt sent:** `USER: <image>\\n{q} ASSISTANT:`")
        return ans, heat, fig, info

    examples_dir = os.path.join(ROOT, "data", "synthetic", "images")
    ex = [p for p in sorted(glob.glob(os.path.join(examples_dir, "*.png")))
          if any(k in os.path.basename(p) for k in ("gesture_thumbs_up_0", "face_surprised_1", "avatar_03",
                                                     "scene_outdoor_04", "scene_indoor_07"))]

    with gr.Blocks(title="G5 LLaVA demo") as demo:
        gr.Markdown("## CS-417 G5 - LLaVA-1.5-7B (4-bit): English vs Urdu, with attention heat map\n"
                    "Visual Instruction Tuning (Liu et al., NeurIPS 2023). Greedy decoding, so answers are repeatable.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image")
                lang = gr.Radio(["English", "Urdu", "Urdu (answer in Urdu)"], value="English", label="Instruction language")
                preset = gr.Dropdown(list(PRESETS), value="Which gesture? (multiple choice)", label="Preset question")
                question = gr.Textbox(lines=3, label="Question", value=PRESETS["Which gesture? (multiple choice)"][0])
                with gr.Row():
                    show_attn = gr.Checkbox(value=True, label="Show attention heat map")
                    layers = gr.Dropdown(["all", "early", "middle", "late"], value="middle", label="Layers")
                    max_tokens = gr.Slider(8, 200, value=80, step=8, label="Max new tokens")
                btn = gr.Button("Ask LLaVA", variant="primary")
            with gr.Column():
                answer = gr.Textbox(lines=6, label="Answer")
                heat = gr.Image(label="Where the answer looked (attention over the 24x24 image patches)")
                plot = gr.Plot(label="Share of attention on image tokens, per layer")
                info = gr.Markdown()
        preset.change(fill, [preset, lang], question)
        lang.change(fill, [preset, lang], question)
        btn.click(run, [image, question, lang, show_attn, layers, max_tokens], [answer, heat, plot, info])
        if ex:
            gr.Examples(ex, inputs=image, label="Synthetic G5 examples")
    return demo


if __name__ == "__main__":
    build_demo().launch(share=True)
