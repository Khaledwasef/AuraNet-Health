"""
camera_monitor.py: continuous home-safety monitor on the Raspberry Pi (BLIP-VQA).

Every N seconds: grab a frame -> "is there a person?" -> if yes "is anyone lying on the floor?".
If someone stays "lying" for longer than --alert-after seconds, it raises an alert
(print + alerts.log + snapshot image). The time condition is what separates resting from a fall.

Usage:
  python camera_monitor.py                        # auto-detect Pi camera, else USB camera
  python camera_monitor.py --interval 5 --alert-after 30 --quant
  python camera_monitor.py --camera usb
  python camera_monitor.py --image l.jpg --alert-after 10 --interval 2 --max-minutes 1    # test without a camera

Stop with Ctrl+C. Every cycle is logged to monitor_log.csv.
Requires: Pi camera -> picamera2 (sudo apt install -y python3-picamera2; create the venv with --system-site-packages)
          USB camera -> pip install opencv-python-headless
"""
import argparse, csv, os, platform, sys, tempfile, time
from datetime import datetime
import numpy as np
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering

ap = argparse.ArgumentParser()
ap.add_argument("--diff-threshold", type=float, default=3.0,
                help="if the frame changed less than this (0-255 scale) since the last analysed frame, reuse the last answer (saves CPU/heat). 0 = always analyse")
ap.add_argument("--force-every", type=int, default=6, help="analyse for real at least every N cycles, even if nothing changed")
ap.add_argument("--interval", type=float, default=5.0, help="seconds between checks")
ap.add_argument("--alert-after", type=float, default=30.0, help="seconds of continuous 'lying' before alert")
ap.add_argument("--camera", choices=["auto", "pi", "usb"], default="auto")
ap.add_argument("--image", help="use a still image instead of a camera (for testing)")
ap.add_argument("--quant", action="store_true")
ap.add_argument("--max-minutes", type=float, default=0, help="0 = run until Ctrl+C")
ap.add_argument("--out-dir", default="alerts")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
if a.quant and dev == "cuda":
    print("NOTE: --quant works on CPU only, ignoring it (running on GPU).")
    a.quant = False
torch.set_num_threads(4)

NAME = "Salesforce/blip-vqa-base"
proc = BlipProcessor.from_pretrained(NAME)
model = BlipForQuestionAnswering.from_pretrained(NAME).eval()
if a.quant:
    m = platform.machine().lower()
    torch.backends.quantized.engine = "qnnpack" if ("arm" in m or "aarch64" in m) else "fbgemm"
    model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
model = model.to(dev)
print("Device:", dev, "| quantized:", a.quant)


def ask(img, q):
    inputs = proc(img, q, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=5, num_beams=1)
    return proc.decode(out[0], skip_special_tokens=True).strip().lower()


# ---- fast path: run the image encoder (ViT) once per frame, reuse it for both questions ----
tcfg = model.config.text_config
fast_ok = True


@torch.inference_mode()
def encode_image(img):
    pv = proc(images=img, return_tensors="pt").pixel_values.to(dev)
    return model.vision_model(pixel_values=pv)[0]


@torch.inference_mode()
def ask_from_embeds(image_embeds, q):
    tok = proc.tokenizer(q, return_tensors="pt").to(dev)
    img_mask = torch.ones(image_embeds.shape[:-1], dtype=torch.long, device=dev)
    q_emb = model.text_encoder(input_ids=tok.input_ids, attention_mask=tok.attention_mask,
                               encoder_hidden_states=image_embeds, encoder_attention_mask=img_mask,
                               return_dict=False)[0]
    q_mask = torch.ones(q_emb.shape[:-1], dtype=torch.long, device=dev)
    bos = torch.full((1, 1), tcfg.bos_token_id, dtype=torch.long, device=dev)
    out = model.text_decoder.generate(input_ids=bos, eos_token_id=tcfg.sep_token_id,
                                      pad_token_id=tcfg.pad_token_id, encoder_hidden_states=q_emb,
                                      encoder_attention_mask=q_mask, max_new_tokens=5, num_beams=1)
    return proc.decode(out[0], skip_special_tokens=True).strip().lower()


Q_PERSON = "Is there a person in the image?"
Q_LYING = "Is anyone lying on the floor?"


def classify(frame):
    """Returns (person, lying) as 'yes'/'no' strings."""
    global fast_ok
    if fast_ok:
        try:
            emb = encode_image(frame)
            person = ask_from_embeds(emb, Q_PERSON)
            lying = ask_from_embeds(emb, Q_LYING) if person == "yes" else "no"
            return person, lying
        except Exception as e:
            print("fast path failed, using the normal path:", repr(e))
            fast_ok = False
    person = ask(frame, Q_PERSON)
    lying = ask(frame, Q_LYING) if person == "yes" else "no"
    return person, lying


def open_camera(kind):
    """Returns (grab_function, close_function)."""
    if a.image:
        img = Image.open(a.image).convert("RGB")
        return (lambda: img.copy()), (lambda: None)
    if kind in ("auto", "pi"):
        try:
            from picamera2 import Picamera2
            cam = Picamera2()
            cam.configure(cam.create_still_configuration(main={"size": (1280, 720)}))
            cam.start()
            time.sleep(1.5)
            tmp = os.path.join(tempfile.gettempdir(), "frame_cam.jpg")

            def grab():
                cam.capture_file(tmp)
                return Image.open(tmp).convert("RGB")

            print("Camera: Raspberry Pi camera (picamera2)")
            return grab, cam.stop
        except Exception as e:
            if kind == "pi":
                sys.exit(f"Pi camera failed: {e}")
            print("Pi camera not available, trying USB camera:", e)
    try:
        import cv2
        import numpy as np
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            sys.exit("No camera found (tried Pi camera and USB camera).")
        for _ in range(5):  # let exposure settle
            cap.read()

        def grab():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("camera read failed")
            return Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))  # BGR -> RGB

        print("Camera: USB camera (OpenCV)")
        return grab, cap.release
    except ImportError:
        sys.exit("OpenCV missing: pip install opencv-python-headless")


grab, close = open_camera(a.camera)
os.makedirs(a.out_dir, exist_ok=True)

new_log = not os.path.exists("monitor_log.csv")
log = open("monitor_log.csv", "a", newline="", encoding="utf-8")
w = csv.writer(log)
if new_log:
    w.writerow(["time", "person", "lying", "seconds_lying", "latency_s", "alert", "skipped"])

prev_small = None
last_state = None
n_cycles = 0
lying_since = None
alerted = False
start = time.monotonic()
print(f"Monitoring... interval={a.interval}s, alert after {a.alert_after}s lying. Ctrl+C to stop.")
try:
    while True:
        cycle = time.monotonic()
        frame = grab()
        t = time.time()
        small = np.asarray(frame.convert("L").resize((64, 36)), dtype=np.float32)
        change = None if prev_small is None else float(np.abs(small - prev_small).mean())
        n_cycles += 1
        skipped = 0
        if (a.diff_threshold > 0 and change is not None and change < a.diff_threshold
                and last_state is not None and n_cycles % a.force_every != 0):
            person, lying = last_state      # scene unchanged -> reuse last answer
            skipped = 1
        else:
            person, lying = classify(frame)
            last_state = (person, lying)
            prev_small = small
        latency = time.time() - t

        now = time.monotonic()
        alert_now = 0
        if lying == "yes":
            if lying_since is None:
                lying_since = now
            dur = now - lying_since
            if dur >= a.alert_after and not alerted:
                alerted = True
                alert_now = 1
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap = os.path.join(a.out_dir, f"alert_{stamp}.jpg")
                frame.save(snap)
                msg = f"{datetime.now().isoformat(timespec='seconds')} ALERT: person lying for {dur:.0f}s -> {snap}"
                print("\n" + "!" * 10, msg)
                with open("alerts.log", "a", encoding="utf-8") as f:
                    f.write(msg + "\n")
        else:
            lying_since = None
            alerted = False
            dur = 0.0

        w.writerow([datetime.now().isoformat(timespec="seconds"), person, lying, round(dur, 1), round(latency, 2), alert_now, skipped])
        log.flush()
        print(f"{datetime.now():%H:%M:%S} person={person} lying={lying} lying_for={dur:.0f}s ({latency:.2f}s){' [unchanged, reused]' if skipped else ''}")

        if a.max_minutes and (now - start) / 60 >= a.max_minutes:
            break
        time.sleep(max(0.0, a.interval - (time.monotonic() - cycle)))
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    log.close()
    close()
