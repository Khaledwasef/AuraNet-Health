import time, sys, platform, shutil, subprocess, torch, psutil
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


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
#   python blip_test_v2.py room.jpg            -> normal (fp32)
#   python blip_test_v2.py room.jpg --quant    -> int8 quantization (CPU only, e.g. Raspberry Pi)
#   python blip_test_v2.py a.jpg b.jpg         -> several images

quant = "--quant" in sys.argv
paths = [a for a in sys.argv[1:] if not a.startswith("--")]
if not paths:
    sys.exit("Usage: python blip_test_v2.py image.jpg [more.jpg] [--quant]")

dev = "cuda" if torch.cuda.is_available() else "cpu"
if quant and dev == "cuda":
    print("NOTE: --quant works on CPU only, ignoring it (running on GPU).")
    quant = False

torch.set_num_threads(4)
print("Device:", dev, "| quantized:", quant)

name = "Salesforce/blip-image-captioning-base"
proc = BlipProcessor.from_pretrained(name)
model = BlipForConditionalGeneration.from_pretrained(name).eval()

if quant:
    model = quantize_int8(model)

model = model.to(dev)


def pi_temp():
    if shutil.which("vcgencmd"):
        try:
            return subprocess.check_output(["vcgencmd", "measure_temp"], text=True).strip().replace("temp=", "")
        except Exception:
            pass
    return "n/a"


def caption(img):
    inputs = proc(img, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=30, num_beams=1)
    return proc.decode(out[0], skip_special_tokens=True)


# warm-up (not counted)
caption(Image.open(paths[0]).convert("RGB"))

times = []
for p in paths:
    img = Image.open(p).convert("RGB")
    for i in range(3):
        t = time.time()
        text = caption(img)
        dt = time.time() - t
        times.append(dt)
        print(f"{p} run {i}: {dt:.2f}s | {text}")

avg = sum(times) / len(times)
print(f"\nAverage latency: {avg:.2f}s (~{1 / avg:.2f} FPS)")
print("RAM MB:", psutil.Process().memory_info().rss // 2**20,
      "| CPU%:", psutil.cpu_percent(interval=0.5),
      "| Pi temp:", pi_temp())
