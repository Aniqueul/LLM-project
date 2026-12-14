"""Load LLaVA-1.5-7B in 4-bit and ask it questions.

Model card: https://huggingface.co/llava-hf/llava-1.5-7b-hf (no access approval needed).
Prompt format of LLaVA-1.5:  "USER: <image>\\n{question} ASSISTANT:"
"""
import time

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
_CACHE = {}


def load_llava(model_id=MODEL_ID, quant="4bit", attn="sdpa"):
    """Load model + processor once and cache them (re-running the cell is free).

    quant: '4bit' (default, ~4-5 GB VRAM, fits a free Colab T4), '8bit' or 'fp16' (needs ~15 GB).
    attn:  'sdpa' (fast) or 'eager' (needed to read attention weights for the heat-map view).
    """
    key = (model_id, quant, attn)
    if key in _CACHE:
        return _CACHE[key]
    import gc

    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

    # free the previous model first (set your own `model` variable to None too)
    _CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    kw = dict(device_map="auto", attn_implementation=attn, low_cpu_mem_usage=True)
    if quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    elif quant == "8bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    t0 = time.time()
    # transformers >= 4.56 renamed torch_dtype -> dtype. Passing the wrong one is silently
    # ignored and leaves the non-quantised layers in float32, so pick by version.
    import transformers
    from packaging.version import Version
    dkey = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    kw[dkey] = torch.float16
    model = LlavaForConditionalGeneration.from_pretrained(model_id, **kw)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"      # required for batched generation
    print(f"Loaded {model_id} ({quant}, attn={attn}) in {time.time() - t0:.0f}s; "
          f"GPU memory {gpu_mem_gb():.2f} GB")
    _CACHE[key] = (model, processor)
    return model, processor


def gpu_mem_gb():
    try:
        import torch
        return torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    except Exception:
        return 0.0


def build_prompt(processor, question):
    """LLaVA-1.5 chat format. Uses the processor's chat template when available."""
    conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    try:
        return processor.apply_chat_template(conv, add_generation_prompt=True)
    except Exception:
        return f"USER: <image>\n{question} ASSISTANT:"


def ask_batch(model, processor, images, questions, max_new_tokens=32):
    """Greedy (deterministic) answers for a batch of (image, question) pairs."""
    import torch
    prompts = [build_prompt(processor, q) for q in questions]
    inputs = processor(images=[im.convert("RGB") for im in images], text=prompts,
                       return_tensors="pt", padding=True)
    inputs = {k: (v.to(model.device, torch.float16) if v.dtype.is_floating_point else v.to(model.device))
              for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id)
    new = out[:, inputs["input_ids"].shape[1]:]
    return [processor.tokenizer.decode(x, skip_special_tokens=True).strip() for x in new]


def ask(model, processor, image, question, max_new_tokens=32):
    return ask_batch(model, processor, [image], [question], max_new_tokens)[0]
