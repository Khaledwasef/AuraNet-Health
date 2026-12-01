"""
eval_blip.py: automatic accuracy evaluation of BLIP-VQA against your own ground truth.

Step 1: make a template (one row per image x question), then fill the "answer" column with yes / no:
  python eval_blip.py --make-template room.jpg l.jpg n.jpeg n1.jpeg
Step 2: run the evaluation:
  python eval_blip.py
  python eval_blip.py --quant            # int8 (CPU only)
  python eval_blip.py --truth my.csv --out eval_results.csv

Ground truth CSV columns: image, question, answer   (Excel "CSV UTF-8" is fine; rows with empty answer are skipped)
"""
import argparse, csv, os, platform, sys, time
from collections import defaultdict

DEFAULT_QUESTIONS = [
    "Is there a person in the image?",
    "Is anyone lying on the floor?",
    "Is there a wet floor?",
    "Is there a bag on the floor?",
    "Are there stairs in the image?",
]

ap = argparse.ArgumentParser()
ap.add_argument("--make-template", nargs="+", metavar="IMAGE")
ap.add_argument("--truth", default="ground_truth.csv")
ap.add_argument("--out", default="eval_results.csv")
ap.add_argument("--quant", action="store_true")
ap.add_argument("--force", action="store_true", help="overwrite an existing template")
args = ap.parse_args()

if args.make_template:
    if os.path.exists(args.truth) and not args.force:
        sys.exit(f"{args.truth} already exists (use --force to overwrite).")
    with open(args.truth, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "question", "answer"])
        for img in args.make_template:
            for q in DEFAULT_QUESTIONS:
                w.writerow([img, q, ""])
    sys.exit(f"Template saved: {args.truth}. Fill the 'answer' column with yes/no, then run: python eval_blip.py")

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



def norm(s):
    s = str(s).strip().lower()
    return {"نعم": "yes", "ايوه": "yes", "أيوه": "yes", "y": "yes", "true": "yes", "1": "yes",
            "لا": "no", "n": "no", "false": "no", "0": "no"}.get(s, s)


rows = []
with open(args.truth, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if (r.get("answer") or "").strip():
            rows.append(r)
if not rows:
    sys.exit("No filled answers found in " + args.truth)

dev = "cuda" if torch.cuda.is_available() else "cpu"
if args.quant and dev == "cuda":
    print("NOTE: --quant works on CPU only, ignoring it (running on GPU).")
    args.quant = False
torch.set_num_threads(4)

NAME = "Salesforce/blip-vqa-base"
proc = BlipProcessor.from_pretrained(NAME)
model = BlipForQuestionAnswering.from_pretrained(NAME).eval()
if args.quant:
    model = quantize_int8(model)
model = model.to(dev)
print("Device:", dev, "| quantized:", args.quant)


def ask(img, q):
    inputs = proc(img, q, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=5, num_beams=1)
    return proc.decode(out[0], skip_special_tokens=True)


cache = {}
results = []
warmed = False
for r in rows:
    path = r["image"]
    if path not in cache:
        if not os.path.exists(path):
            print("SKIP (image not found):", path)
            cache[path] = None
        else:
            cache[path] = Image.open(path).convert("RGB")
    img = cache[path]
    if img is None:
        continue
    if not warmed:
        ask(img, r["question"])  # warm-up, not counted
        warmed = True
    t = time.time()
    pred = ask(img, r["question"])
    dt = time.time() - t
    truth = norm(r["answer"])
    results.append({"image": path, "question": r["question"], "truth": truth, "pred": norm(pred),
                    "correct": int(norm(pred) == truth), "seconds": round(dt, 3)})

with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["image", "question", "truth", "pred", "correct", "seconds"])
    w.writeheader()
    w.writerows(results)

per_q = defaultdict(lambda: [0, 0, 0, 0])   # n, correct, false-pos, false-neg
per_img = defaultdict(lambda: [0, 0])
fp = fn = 0
for r in results:
    s = per_q[r["question"]]
    s[0] += 1
    s[1] += r["correct"]
    per_img[r["image"]][0] += 1
    per_img[r["image"]][1] += r["correct"]
    if r["truth"] == "no" and r["pred"] == "yes":
        fp += 1
        s[2] += 1
    if r["truth"] == "yes" and r["pred"] == "no":
        fn += 1
        s[3] += 1

print("\n=== Accuracy per question (FP = said yes but truth no, FN = said no but truth yes) ===")
for q, (n, c, qfp, qfn) in per_q.items():
    print(f"{c}/{n} ({100 * c / n:.0f}%) FP={qfp} FN={qfn} | {q}")
print("\n=== Accuracy per image ===")
for p, (n, c) in per_img.items():
    print(f"{c}/{n} ({100 * c / n:.0f}%) | {p}")
tot = len(results)
cor = sum(r["correct"] for r in results)
print(f"\nOverall: {cor}/{tot} ({100 * cor / tot:.0f}%)")
print(f"False positives (said yes, truth no): {fp} | False negatives (said no, truth yes): {fn}")
print(f"Avg latency: {sum(r['seconds'] for r in results) / tot:.2f}s per question")
print("Details saved to", args.out)
print("Note: with few images the percentages are not reliable; aim for ~10+ images.")
if any(r["pred"] not in ("yes", "no") for r in results):
    odd = [f"{r['question']} -> {r['pred']}" for r in results if r["pred"] not in ("yes", "no")]
    print("Non yes/no answers (counted as wrong unless your truth matches):")
    for o in odd[:10]:
        print("  ", o)
