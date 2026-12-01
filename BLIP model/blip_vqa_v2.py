import time, sys, platform, torch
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


# Usage:
#   python blip_vqa_v2.py l.jpg           -> normal (fp32)
#   python blip_vqa_v2.py l.jpg --quant   -> int8 quantization (CPU only, e.g. Raspberry Pi)

quant = "--quant" in sys.argv
paths = [a for a in sys.argv[1:] if not a.startswith("--")]
if not paths:
    sys.exit("Usage: python blip_vqa_v2.py image.jpg [--quant]")

dev = "cuda" if torch.cuda.is_available() else "cpu"
if quant and dev == "cuda":
    print("NOTE: --quant works on CPU only, ignoring it (running on GPU).")
    quant = False

torch.set_num_threads(4)
print("Device:", dev, "| quantized:", quant)

name = "Salesforce/blip-vqa-base"
proc = BlipProcessor.from_pretrained(name)
model = BlipForQuestionAnswering.from_pretrained(name).eval()

if quant:
    model = quantize_int8(model)

model = model.to(dev)

img = Image.open(paths[0]).convert("RGB")

questions = [
    # people / posture
    "Is there a person in the image?",
    "Is anyone lying on the floor?",
    "Is anyone sitting?",
    "Is anyone standing?",
    "Is there more than one person?",
    "Is the person on the ground?",
    "Is the person holding something?",
    "How many people are in the image?",
    # floor hazards
    "Is there a wet floor?",
    "Is there a bag on the floor?",
    "Is there a cable on the floor?",
    "Is there a toy on the floor?",
    "Is there a rug or carpet on the floor?",
    "Is the floor clean?",
    # environment
    "Are there stairs in the image?",
    "Is there a chair?",
    "Is there a bed?",
    "Is there a sofa?",
    "Is there a table?",
    "Is the room bright?",
    "Is the room dark?",
    "Is there a window?",
    "Is the door open?",
    # risks
    "Is there a fire?",
    "Is there smoke?",
    "Is there a pet?",
]

# warm-up (not counted)
with torch.inference_mode():
    w = proc(img, questions[0], return_tensors="pt").to(dev)
    model.generate(**w, max_new_tokens=5, num_beams=1)

total = 0.0
for q in questions:
    t = time.time()
    inputs = proc(img, q, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=5, num_beams=1)
    dt = time.time() - t
    total += dt
    print(f"{dt:.2f}s | Q: {q} | A: {proc.decode(out[0], skip_special_tokens=True)}")

print(f"\nAverage per question: {total / len(questions):.2f}s")
