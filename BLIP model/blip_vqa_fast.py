"""
blip_vqa_fast.py: BLIP-VQA that runs the heavy image encoder (ViT) ONCE per image
and reuses its output for every question (instead of re-running it per question).

Usage:
  python blip_vqa_fast.py l.jpg
  python blip_vqa_fast.py l.jpg --quant      # int8 (CPU only)
  python blip_vqa_fast.py l.jpg --check      # compare with the normal path: same answers? how much faster?
  python blip_vqa_fast.py l.jpg --check --batch   # also try all questions in one batched pass

If the fast path fails on your transformers version, it prints the error and falls back to the normal path.
"""
import argparse, platform, sys, time
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering


def quantize_int8(model):
    """int8 dynamic quantization. Picks an engine this PyTorch build supports; falls back to fp32 if none works."""
    arm = any(k in platform.machine().lower() for k in ("arm", "aarch64"))
    supported = list(torch.backends.quantized.supported_engines)
    order = (["qnnpack"] if arm else []) + ["fbgemm", "x86", "qnnpack", "onednn"]
    for eng in order:
        if eng in supported:
            try:
                torch.backends.quantized.engine = eng
                q = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                print("quantization engine:", eng)
                return q
            except Exception as e:
                print(f"engine {eng} failed: {e!r}")
    print("WARNING: int8 quantization is not available in this PyTorch build, running fp32. Supported engines:", supported)
    return model


ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--quant", action="store_true")
ap.add_argument("--check", action="store_true")
ap.add_argument("--batch", action="store_true", help="also try answering all questions in one batched pass")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
if a.quant and dev == "cuda":
    print("NOTE: --quant works on CPU only, ignoring it (running on GPU).")
    a.quant = False
torch.set_num_threads(4)
print("Device:", dev, "| quantized:", a.quant)

NAME = "Salesforce/blip-vqa-base"
proc = BlipProcessor.from_pretrained(NAME)
model = BlipForQuestionAnswering.from_pretrained(NAME).eval()
if a.quant:
    model = quantize_int8(model)
model = model.to(dev)

QUESTIONS = [
    "Is there a person in the image?",
    "Is anyone lying on the floor?",
    "Is anyone sitting?",
    "Is there a wet floor?",
    "Is there a bag on the floor?",
    "Is there a cable on the floor?",
    "Are there stairs in the image?",
    "Is there a chair?",
]

img = Image.open(a.image).convert("RGB")
tcfg = model.config.text_config


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


# ---------- normal path: full model per question ----------
def ask_standard(q):
    inputs = proc(img, q, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=5, num_beams=1)
    return proc.decode(out[0], skip_special_tokens=True).strip()


# ---------- fast path: ViT once, then text encoder + decoder per question ----------
@torch.inference_mode()
def encode_image():
    pixel_values = proc(images=img, return_tensors="pt").pixel_values.to(dev)
    return model.vision_model(pixel_values=pixel_values)[0]


@torch.inference_mode()
def ask_from_embeds(image_embeds, q):
    tok = proc.tokenizer(q, return_tensors="pt").to(dev)
    img_mask = torch.ones(image_embeds.shape[:-1], dtype=torch.long, device=dev)
    q_emb = model.text_encoder(
        input_ids=tok.input_ids,
        attention_mask=tok.attention_mask,
        encoder_hidden_states=image_embeds,
        encoder_attention_mask=img_mask,
        return_dict=False,
    )[0]
    q_mask = torch.ones(q_emb.shape[:-1], dtype=torch.long, device=dev)
    bos = torch.full((1, 1), tcfg.bos_token_id, dtype=torch.long, device=dev)
    out = model.text_decoder.generate(
        input_ids=bos,
        eos_token_id=tcfg.sep_token_id,
        pad_token_id=tcfg.pad_token_id,
        encoder_hidden_states=q_emb,
        encoder_attention_mask=q_mask,
        max_new_tokens=5,
        num_beams=1,
    )
    return proc.decode(out[0], skip_special_tokens=True).strip()


@torch.inference_mode()
def ask_batch(image_embeds, questions):
    """All questions in ONE pass (batched text encoder + decoder), on top of the single ViT pass."""
    n = len(questions)
    tok = proc.tokenizer(questions, return_tensors="pt", padding=True).to(dev)
    emb = image_embeds.expand(n, -1, -1)
    img_mask = torch.ones(emb.shape[:-1], dtype=torch.long, device=dev)
    q_emb = model.text_encoder(input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                               encoder_hidden_states=emb, encoder_attention_mask=img_mask,
                               return_dict=False)[0]
    bos = torch.full((n, 1), tcfg.bos_token_id, dtype=torch.long, device=dev)
    out = model.text_decoder.generate(input_ids=bos, eos_token_id=tcfg.sep_token_id,
                                      pad_token_id=tcfg.pad_token_id, encoder_hidden_states=q_emb,
                                      encoder_attention_mask=tok.attention_mask, max_new_tokens=5, num_beams=1)
    return [proc.decode(o, skip_special_tokens=True).strip() for o in out]


def run_fast():
    answers = []
    sync(); t = time.time()
    embeds = encode_image()
    sync(); t_vit = time.time() - t
    for q in QUESTIONS:
        sync(); t = time.time()
        ans = ask_from_embeds(embeds, q)
        sync(); answers.append((q, ans, time.time() - t))
    return t_vit, answers


def run_standard():
    answers = []
    for q in QUESTIONS:
        sync(); t = time.time()
        ans = ask_standard(q)
        sync(); answers.append((q, ans, time.time() - t))
    return answers


# warm-up for both paths (not counted)
ask_standard(QUESTIONS[0])
fast_ok = True
try:
    ask_from_embeds(encode_image(), QUESTIONS[0])
except Exception as e:
    fast_ok = False
    print("FAST PATH FAILED, falling back to the normal path:", repr(e))

if fast_ok:
    t_vit, fast = run_fast()
    total_fast = t_vit + sum(x[2] for x in fast)
    print(f"\n[fast] image encoder once: {t_vit:.2f}s")
    for q, ans, dt in fast:
        print(f"{dt:.2f}s | {q} -> {ans}")
    print(f"[fast] total for {len(QUESTIONS)} questions: {total_fast:.2f}s")
    if a.batch:
        try:
            embeds = encode_image()
            ask_batch(embeds, QUESTIONS)  # warm-up
            sync(); t = time.time()
            embeds = encode_image()
            batch_answers = ask_batch(embeds, QUESTIONS)
            sync(); total_batch = time.time() - t
            print(f"\n[fast+batch] image encoder once + all questions in one pass: {total_batch:.2f}s")
            for q, ans in zip(QUESTIONS, batch_answers):
                print(f"   {q} -> {ans}")
            diff = [q for (q, f_ans, _), b_ans in zip(fast, batch_answers) if f_ans.lower() != b_ans.lower()]
            print("batch answers identical to sequential" if not diff else f"batch differs from sequential on {len(diff)} questions: {diff}")
        except Exception as e:
            print("BATCH MODE FAILED:", repr(e))
    if a.check:
        std = run_standard()
        total_std = sum(x[2] for x in std)
        mismatches = [(f[0], f[1], s[1]) for f, s in zip(fast, std) if f[1].lower() != s[1].lower()]
        print(f"\n[standard] total for {len(QUESTIONS)} questions: {total_std:.2f}s")
        print(f"speed-up: x{total_std / total_fast:.2f}")
        print("answers identical" if not mismatches else f"{len(mismatches)} different answers:")
        for q, f_ans, s_ans in mismatches:
            print(f"  {q} fast={f_ans} standard={s_ans}")
else:
    std = run_standard()
    for q, ans, dt in std:
        print(f"{dt:.2f}s | {q} -> {ans}")
    print(f"[standard] total: {sum(x[2] for x in std):.2f}s")
