import os
import sys
import time
import threading
import gc
import platform
import warnings
from datetime import datetime
import cv2
import torch
import onnxruntime as ort
from PIL import Image
from ram.models import ram_plus
from ram import get_transform

warnings.filterwarnings("ignore")

# ================= 1. System & Medical Safety Settings =================
video_path = 0  # Change to video file path (e.g. r"test.mp4") or keep 0 for camera
NORMAL_SCAN_INTERVAL = 1.5          # Normal vision scan every 1.5s
ALERT_SCAN_INTERVAL = 0.0           # Rapid vision scan during fall or tripping
CONFIRM_FALL_AFTER_SEC = 3.0        # Must remain down >= 3.0s to confirm fall
SLEEP_CONFIRM_SEC = 5.0             # Must remain in sleep/doze state >= 5.0s to log sleeping
EMERGENCY_FOLDER = "EMERGENCY"
PRINT_RAW_TAGS = False              # Set True to print compact sorted tags below status
MAX_DISPLAY_TAGS = 7                # Max tags shown when PRINT_RAW_TAGS is True

# ================= 2. Load Optimized RAM++ (ONNX INT8 + Split Head) =================
print("⏳ Loading Vision System (RAM++ ONNX INT8)...")
image_size = 384
transform = get_transform(image_size=image_size)
ram_model = ram_plus(pretrained="ram_plus_tagging_head.pth", image_size=image_size, vit='swin_l')
ram_model.eval()
del ram_model.visual_encoder
gc.collect()

sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 4
ort_session = ort.InferenceSession("ram_plus_visual_384_int8.onnx", sess_options, providers=['CPUExecutionProvider'])

def onnx_visual_forward(image_tensor):
    ort_inputs = {'image': image_tensor.numpy()}
    return torch.from_numpy(ort_session.run(None, ort_inputs)[0])

ram_model.visual_encoder = onnx_visual_forward

# ================= 3. Expanded Clinical & Scene Dictionaries =================
HIGH_RISK_SURFACES = {"floor", "tile", "marble", "concrete", "stairs", "bathroom", "kitchen", "rug", "carpet", "mat", "doormat"}
HAZARDS = {
    "wire", "cable", "cord", "knife", "water", "wet", "glass", "stairs",
    "bathtub", "toilet", "rug", "carpet", "mat", "step", "threshold", "spill"
}
TRIP_SURFACE_WORDS = {"rug", "carpet", "mat", "doormat", "cord", "cable", "wire", "stairs", "step"}
MOBILITY_AIDS = {"cane", "walker", "wheelchair", "crutch", "handrail", "railing"}

PEOPLE_WORDS = {"person", "man", "woman", "boy", "girl", "elderly", "people", "patient", "human"}
SEVERE_FALL_WORDS = {"fall", "fallen", "falling", "collapsed", "unconscious", "slip", "slipping", "slipped", "tumble", "tumbling"}
FALL_WORDS = SEVERE_FALL_WORDS | {"lying", "lay", "lie", "crawl", "crawling"}
STUMBLE_WORDS = {"stumble", "stumbling", "trip", "tripping", "lurch", "totter", "wobble", "balance"}

SLEEP_WORDS = {
    "sleep", "sleeping", "asleep", "nap", "napping", "doze", "dozing", "slumber",
    "eyes closed", "closed eyes", "sleepy", "drowsy"
}

FATIGUE_WORDS = {
    "bend", "bending", "crouch", "crouching", "kneel", "kneeling",
    "stoop", "stooping", "squat", "squatting", "lean", "leaning", "stretch", "reaching"
}
WALK_WORDS = {"walk", "walking", "run", "running", "stroll", "strolling", "pace", "pacing"}
STAND_WORDS = {"stand", "standing"}
SIT_WORDS = {"sit", "sitting", "seated", "chair", "armchair", "wheelchair"}

patient_memory = {
    "last_state": None,
    "pre_fall_state": "unknown",
    "last_place": "Living Room",
    "mobility_aid": None,
    "fall_start_ts": None,
    "continuous_fall_frames": 0,
    "sleep_start_ts": None,
    "sleep_logged": False,
    "emergency_triggered": False,
    "key_events": []
}

latest_analyzed_frame = None
stop_event = threading.Event()
frame_lock = threading.Lock()
current_frame = None
current_time_sec = 0.0

def _reset_sleep_tracker():
    patient_memory["sleep_start_ts"] = None
    patient_memory["sleep_logged"] = False

def format_clean_tags(raw_tags_str, max_tags=MAX_DISPLAY_TAGS):
    unique_tags = []
    seen = set()
    for t in raw_tags_str.split("|"):
        clean = t.strip().lower()
        if clean and clean not in seen:
            seen.add(clean)
            unique_tags.append(clean)
    unique_tags.sort()
    if len(unique_tags) > max_tags:
        shown = unique_tags[:max_tags]
        return f"{', '.join(shown)} (+{len(unique_tags) - max_tags})"
    return ", ".join(unique_tags)

def detect_room_accurately(tag_set, prev_place):
    if tag_set & {"bathroom", "toilet", "bathtub", "shower", "sink"}:
        return "Bathroom"
    if tag_set & {"kitchen", "stove", "refrigerator", "oven", "microwave"}:
        return "Kitchen"
    if tag_set & {"stairs", "staircase", "step"}:
        return "Stairs"
    if tag_set & {"hallway", "corridor", "doorway"}:
        return "Hallway"
    if tag_set & {"bedroom", "bed", "pillow", "headboard"}:
        return "Bedroom"
    if tag_set & {"living room", "dining room", "dinning table", "dining table", "sofa", "couch", "television", "tv", "armchair"}:
        return "Living Room"
    return prev_place

# ================= 4. Emergency Action Handler =================
def trigger_audible_alarm():
    try:
        if stop_event.is_set():
            return
        if platform.system() == "Windows":
            import winsound
            for _ in range(3):
                if stop_event.is_set():
                    break
                winsound.Beep(1200, 300)
        else:
            print("\a\a\a", end="", flush=True)
    except Exception:
        pass

def execute_emergency_protocol(reason_title, ts_sec, place, pre_state, aid, hazards_found, frame_img):
    if stop_event.is_set():
        return
    os.makedirs(EMERGENCY_FOLDER, exist_ok=True)
    now = datetime.now()
    real_time = now.strftime("%Y-%m-%d %H:%M:%S")
    file_stamp = now.strftime("%Y%m%d_%H%M%S")
    evidence_file = os.path.join(EMERGENCY_FOLDER, f"EMERGENCY_{file_stamp}_{int(ts_sec)}s.jpg")

    if frame_img is not None:
        cv2.imwrite(evidence_file, frame_img)

    hazards_str = ", ".join(hazards_found) if hazards_found else "None noted"
    aid_str = aid or "None"

    dispatch_msg = (
        f"\n{'!'*75}\n"
        f"🚨 EMERGENCY DISPATCH | {real_time} (Video: {ts_sec:.2f}s)\n"
        f"   • Reason   : {reason_title}\n"
        f"   • Location : {place} (Prior state: {pre_state})\n"
        f"   • Aid/Hazard: Aid={aid_str} | Hazards={hazards_str}\n"
        f"   • Evidence : {evidence_file}\n"
        f"{'!'*75}"
    )
    print(dispatch_msg)

    log_path = os.path.join(EMERGENCY_FOLDER, "emergency_dispatch.log")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(dispatch_msg + "\n")

    threading.Thread(target=trigger_audible_alarm, daemon=True).start()

# ================= 5. Clean Clinical Scene Analyzer =================
def classify_state(tag_set, prev_state):
    if not (tag_set & PEOPLE_WORDS):
        return "empty"

    if tag_set & SEVERE_FALL_WORDS:
        if any(w in tag_set for w in ["bed", "sofa", "couch"]) and "floor" not in tag_set:
            return "resting"
        return "fallen"

    if tag_set & SLEEP_WORDS:
        return "sleeping"

    if (tag_set & STUMBLE_WORDS) or ((tag_set & TRIP_SURFACE_WORDS) and (tag_set & (WALK_WORDS | FATIGUE_WORDS))):
        return "tripping"

    if tag_set & FATIGUE_WORDS:
        return "tired"

    if "floor" in tag_set and not ((WALK_WORDS | STAND_WORDS) & tag_set):
        if prev_state in ["walking", "standing", "tired", "tripping", "fallen", "present"]:
            return "fallen"

    if tag_set & FALL_WORDS:
        if any(w in tag_set for w in ["bed", "sofa", "couch"]) and "floor" not in tag_set:
            return "resting"
        return "fallen"

    if tag_set & WALK_WORDS:
        return "walking"
    if tag_set & STAND_WORDS:
        return "standing"
    if tag_set & SIT_WORDS:
        return "sitting"
    return "present"

def analyze_patient_scene(raw_tags_str, current_ts, frame_img):
    global latest_analyzed_frame
    latest_analyzed_frame = frame_img.copy()

    tag_set = {t.strip().lower() for t in raw_tags_str.split("|") if t.strip()}

    place = detect_room_accurately(tag_set, patient_memory["last_place"])
    patient_memory["last_place"] = place

    found_aids = [a for a in MOBILITY_AIDS if a in tag_set]
    if found_aids:
        patient_memory["mobility_aid"] = found_aids[0]
    aid = patient_memory["mobility_aid"]

    found_hazards = sorted(list((HIGH_RISK_SURFACES | HAZARDS) & tag_set))
    trip_objs = sorted(list(TRIP_SURFACE_WORDS & tag_set))

    prev = patient_memory["last_state"]
    curr = classify_state(tag_set, prev)
    was_verifying_fall = (patient_memory["fall_start_ts"] is not None) and (curr in ["standing", "walking", "sitting", "tripping", "resting", "sleeping"])

    line = f"🟢 [NORMAL]      | {place:<12} | Present in room"

    if curr == "empty":
        patient_memory["fall_start_ts"] = None
        patient_memory["continuous_fall_frames"] = 0
        patient_memory["emergency_triggered"] = False
        _reset_sleep_tracker()
        line = f"⚪ [UNOCCUPIED]  | {place:<12} | Room is empty (patient out of view)"

    elif curr in ["sitting", "standing", "walking", "present", "resting"]:
        patient_memory["fall_start_ts"] = None
        patient_memory["continuous_fall_frames"] = 0
        patient_memory["emergency_triggered"] = False
        patient_memory["pre_fall_state"] = curr
        _reset_sleep_tracker()

        action_map = {
            "sitting": "Seated safely",
            "standing": "Standing upright",
            "walking": "Walking steadily",
            "present": "Present in room",
            "resting": "Resting safely on bed/sofa"
        }
        if was_verifying_fall:
            line = f"✅ [RECOVERED]   | {place:<12} | Patient got back up ({action_map[curr]}) — Alarm cancelled"
            patient_memory["key_events"].append(f"[{current_ts:05.2f}s] RECOVERED: Patient got back up in {place}.")
        else:
            line = f"🟢 [NORMAL]      | {place:<12} | {action_map[curr]}"

    elif curr == "tripping":
        patient_memory["pre_fall_state"] = "tripping/rug-hazard"
        _reset_sleep_tracker()
        obj_note = f" near {', '.join(trip_objs)}" if trip_objs else ""
        line = f"🟡 [TRIP RISK]   | {place:<12} | Possible stumble / tripping hazard{obj_note}"
        if prev != "tripping":
            patient_memory["key_events"].append(f"[{current_ts:05.2f}s] TRIP RISK: Possible stumble{obj_note} in {place}.")

    elif curr == "sleeping":
        patient_memory["fall_start_ts"] = None
        patient_memory["continuous_fall_frames"] = 0
        patient_memory["emergency_triggered"] = False

        if patient_memory["sleep_start_ts"] is None:
            patient_memory["sleep_start_ts"] = current_ts
            patient_memory["sleep_logged"] = False

        sleep_duration = current_ts - patient_memory["sleep_start_ts"]
        if sleep_duration >= SLEEP_CONFIRM_SEC:
            line = f"😴 [SLEEPING]   | {place:<12} | Sleeping / eyes closed ({sleep_duration:.1f}s)"
            if not patient_memory["sleep_logged"]:
                patient_memory["sleep_logged"] = True
                patient_memory["pre_fall_state"] = "sleeping"
                patient_memory["key_events"].append(
                    f"[{current_ts:05.2f}s] SLEEP: Patient sleeping in {place} for {sleep_duration:.1f}s."
                )
        else:
            line = f"😪 [DROWSY]     | {place:<12} | Closing eyes / dozing ({sleep_duration:.1f}s / {SLEEP_CONFIRM_SEC:.0f}s)"

    elif curr == "tired":
        patient_memory["pre_fall_state"] = "fatigue/bending"
        _reset_sleep_tracker()
        line = f"⚠️  [FATIGUE]     | {place:<12} | Bending / instability detected (watching closely)"
        if prev != "tired":
            patient_memory["key_events"].append(f"[{current_ts:05.2f}s] WARNING: Patient bent over / showed fatigue in {place}.")

    elif curr == "fallen":
        _reset_sleep_tracker()
        if patient_memory["fall_start_ts"] is None:
            patient_memory["fall_start_ts"] = current_ts
            patient_memory["continuous_fall_frames"] = 1
        else:
            patient_memory["continuous_fall_frames"] += 1

        down_duration = current_ts - patient_memory["fall_start_ts"]
        scan_num = patient_memory["continuous_fall_frames"]
        hazard_note = f" | Hazards: {', '.join(found_hazards)}" if found_hazards else ""

        if down_duration < CONFIRM_FALL_AFTER_SEC:
            line = f"🟠 [VERIFY FALL] | {place:<12} | On floor ({down_duration:.1f}s / {CONFIRM_FALL_AFTER_SEC:.0f}s) — Scan #{scan_num}{hazard_note}"
        else:
            line = f"🚨 [EMERGENCY]   | {place:<12} | Confirmed immobile on floor ({down_duration:.1f}s) — Scan #{scan_num}{hazard_note}"
            if not patient_memory["emergency_triggered"]:
                patient_memory["emergency_triggered"] = True
                patient_memory["key_events"].append(
                    f"[{current_ts:05.2f}s] CRITICAL FALL: Confirmed on floor in {place} for {down_duration:.1f}s (Prior: {patient_memory['pre_fall_state']})."
                )
                execute_emergency_protocol(
                    f"CONFIRMED VISUAL FALL ({down_duration:.1f}s)",
                    current_ts, place, patient_memory["pre_fall_state"], aid, found_hazards, frame_img
                )

    patient_memory["last_state"] = curr
    return line

# ================= 6. Background Vision Thread + Video/Camera Loop =================
def monitor_loop():
    last_ts = -NORMAL_SCAN_INTERVAL
    print("\n" + "=" * 75)
    print("🏥 CLINICAL PATIENT MONITORING SYSTEM STARTED (EXPANDED VISION)")
    print("=" * 75)

    while not stop_event.is_set():
        is_rapid_mode = (patient_memory["fall_start_ts"] is not None) or (patient_memory["last_state"] == "tripping")
        active_interval = ALERT_SCAN_INTERVAL if is_rapid_mode else NORMAL_SCAN_INTERVAL

        with frame_lock:
            frame_ref = current_frame
            ts = current_time_sec

        if frame_ref is not None and (ts - last_ts) >= active_interval:
            frame_copy = frame_ref.copy()
            last_ts = ts

            rgb = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
            img_tensor = transform(Image.fromarray(rgb)).unsqueeze(0)

            t0 = time.time()
            with torch.no_grad():
                tags_en, _ = ram_model.generate_tag(img_tensor)
            infer_dt = time.time() - t0

            if stop_event.is_set():
                break

            status_line = analyze_patient_scene(tags_en[0], ts, frame_copy)
            mins = int(ts // 60)
            secs = ts % 60
            print(f"[{mins:02d}:{secs:05.2f}] ({infer_dt:.2f}s) {status_line}")
            if PRINT_RAW_TAGS:
                print(f"    ↳ Tags: {format_clean_tags(tags_en[0])}")

        stop_event.wait(0.02)

vision_thread = threading.Thread(target=monitor_loop, daemon=True)
vision_thread.start()

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    stop_event.set()
    print(f"Error: Cannot open video/camera source '{video_path}'.")
    sys.exit(1)

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 1.0 or fps > 120.0:
    fps = 30.0
delay_ms = max(1, int(1000 / fps))
frame_idx = 0
start_wall_ts = time.time()
win_name = "Interactive Patient Care Monitor (Press Q or Close Window to Quit)"

try:
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        ts_now = (frame_idx / fps) if isinstance(video_path, str) else (time.time() - start_wall_ts)
        with frame_lock:
            current_frame = frame
            current_time_sec = ts_now

        cv2.imshow(win_name, frame)
        frame_idx += 1

        key = cv2.waitKey(delay_ms) & 0xFF
        if key == ord('q') or key == ord('Q'):
            stop_event.set()
            break

        try:
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                stop_event.set()
                break
        except cv2.error:
            stop_event.set()
            break
except KeyboardInterrupt:
    stop_event.set()
finally:
    stop_event.set()
    cap.release()
    cv2.destroyAllWindows()
    vision_thread.join(timeout=1.5)

print("\n" + "=" * 75)
print("📋 CLINICAL INCIDENT SUMMARY")
print("=" * 75)
if patient_memory["key_events"]:
    for i, ev in enumerate(patient_memory["key_events"], 1):
        print(f"{i}. {ev}")
else:
    print("No abnormal incidents or emergencies recorded during this session.")