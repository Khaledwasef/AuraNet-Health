"""
pi_monitor.py: run any command and log Raspberry Pi temperature / CPU / RAM / throttling every second.

Usage:
  python pi_monitor.py -- python blip_vqa_v2.py l.jpg --quant
  python pi_monitor.py --interval 0.5 --out run_fp32.csv -- python blip_test_v2.py room.jpg
  python pi_monitor.py --label "blip_vqa_v2 int8" -- python blip_vqa_v2.py l.jpg --quant

Output: a CSV (default pi_monitor.csv) + a summary printed at the end.
With --label, one summary row per run is appended to pi_summary.csv (one row per experiment for the results table).
On a non-Pi machine the temperature / clock / throttling columns stay empty.
"""
import argparse, csv, os, shutil, subprocess, sys, time
import psutil


def vc(*args):
    if not shutil.which("vcgencmd"):
        return None
    try:
        return subprocess.check_output(["vcgencmd", *args], text=True, timeout=2).strip()
    except Exception:
        return None


def temp_c():
    out = vc("measure_temp")  # temp=52.0'C
    try:
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        return None


def arm_mhz():
    out = vc("measure_clock", "arm")  # frequency(48)=1500398464
    try:
        return int(out.split("=")[1]) // 1_000_000
    except Exception:
        return None


def throttled():
    out = vc("get_throttled")  # throttled=0x0
    try:
        return int(out.split("=")[1], 16)
    except Exception:
        return None


FLAGS = {
    0: "under-voltage now", 1: "freq capped now", 2: "throttled now", 3: "soft temp limit now",
    16: "under-voltage occurred", 17: "freq cap occurred", 18: "throttling occurred", 19: "soft temp limit occurred",
}


def decode(mask):
    if not mask:
        return []
    return [name for bit, name in FLAGS.items() if mask & (1 << bit)]


def tree_rss_mb(proc):
    try:
        p = psutil.Process(proc.pid)
        total = p.memory_info().rss
        for c in p.children(recursive=True):
            try:
                total += c.memory_info().rss
            except psutil.Error:
                pass
        return total / 2**20
    except psutil.Error:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--out", default="pi_monitor.csv")
    ap.add_argument("--label", default="", help='name for this run, e.g. "blip_vqa_v2 int8" (adds a row to pi_summary.csv)')
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("Usage: python pi_monitor.py -- <command to run>")

    print("Running:", " ".join(cmd))
    proc = subprocess.Popen(cmd)
    psutil.cpu_percent(None)  # prime
    t0 = time.time()
    rows = []
    while proc.poll() is None:
        time.sleep(a.interval)
        th = throttled()
        rows.append({
            "t_sec": round(time.time() - t0, 1),
            "temp_c": temp_c(),
            "cpu_pct": psutil.cpu_percent(None),
            "ram_used_mb": psutil.virtual_memory().used // 2**20,
            "proc_rss_mb": None if (r := tree_rss_mb(proc)) is None else round(r),
            "arm_mhz": arm_mhz(),
            "throttled_hex": None if th is None else hex(th),
        })

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t_sec", "temp_c", "cpu_pct", "ram_used_mb", "proc_rss_mb", "arm_mhz", "throttled_hex"])
        w.writeheader()
        w.writerows(rows)

    def col(k):
        return [r[k] for r in rows if r[k] is not None]

    print("\n=== SUMMARY ===")
    print(f"exit code: {proc.returncode} | duration: {time.time() - t0:.1f}s | samples: {len(rows)}")
    if col("temp_c"):
        print(f"temp: max {max(col('temp_c')):.1f}C | avg {sum(col('temp_c')) / len(col('temp_c')):.1f}C")
    else:
        print("temp: n/a (not a Raspberry Pi)")
    if col("cpu_pct"):
        print(f"CPU%: avg {sum(col('cpu_pct')) / len(col('cpu_pct')):.0f} | max {max(col('cpu_pct')):.0f}")
    if col("ram_used_mb"):
        print(f"system RAM used: peak {max(col('ram_used_mb'))} MB")
    if col("proc_rss_mb"):
        print(f"process RSS: peak {max(col('proc_rss_mb'))} MB")
    if col("arm_mhz"):
        print(f"ARM clock: min {min(col('arm_mhz'))} MHz | max {max(col('arm_mhz'))} MHz")
    masks = [int(r["throttled_hex"], 16) for r in rows if r["throttled_hex"]]
    if masks:
        seen = decode(_or_all(masks))
        print("throttling flags seen:", ", ".join(seen) if seen else "none")
    print("saved:", a.out)

    # one summary row per run -> easy to copy into the results table
    if a.label:
        def avg(k):
            v = col(k)
            return round(sum(v) / len(v), 1) if v else ""

        def mx(k):
            v = col(k)
            return max(v) if v else ""

        new = not os.path.exists("pi_summary.csv")
        with open("pi_summary.csv", "a", newline="", encoding="utf-8") as f:
            sw = csv.writer(f)
            if new:
                sw.writerow(["label", "duration_s", "max_temp_c", "avg_temp_c", "avg_cpu_pct", "max_cpu_pct",
                             "peak_ram_used_mb", "peak_proc_rss_mb", "min_arm_mhz", "throttling_flags", "exit_code"])
            sw.writerow([a.label, round(time.time() - t0, 1), mx("temp_c"), avg("temp_c"), avg("cpu_pct"),
                         mx("cpu_pct"), mx("ram_used_mb"), mx("proc_rss_mb"),
                         min(col("arm_mhz")) if col("arm_mhz") else "",
                         "; ".join(decode(_or_all(masks))) if masks else "", proc.returncode])
        print("added a row to pi_summary.csv")


def _or_all(masks):
    r = 0
    for m in masks:
        r |= m
    return r


if __name__ == "__main__":
    main()
