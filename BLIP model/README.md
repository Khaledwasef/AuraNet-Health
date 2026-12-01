# Home-Safety Image Captioning / VQA on Raspberry Pi (BLIP vs InstructBLIP)

Graduation-project experiments: can an image-captioning / visual-question-answering model run on a
**Raspberry Pi 4 Model B** to support home-safety monitoring (e.g. "is anyone lying on the floor?"),
or does it have to run on a laptop/server?

Models compared:

| Model | Role | Status |
|---|---|---|
| BLIP base (`Salesforce/blip-image-captioning-base`) | Image captioning | Tested on laptop (GPU and CPU) |
| BLIP VQA base (`Salesforce/blip-vqa-base`) | Yes/no safety questions about an image | Tested on laptop (GPU) |
| InstructBLIP | Instruction-following VLM (ViT + Q-Former + LLM) | **Not tested yet** |

> The model weights are **not** stored in this repo. They are downloaded automatically from Hugging Face on first run.

## Files

| File | What it does |
|---|---|
| `blip_test_v1.py`, `blip_vqa_v1.py` | Original baseline scripts (no optimisations) |
| `blip_test_v2.py` | Captioning with `--quant` (int8), warm-up, several images, Pi temperature |
| `blip_vqa_v2.py` | VQA with 26 questions and `--quant` |
| `blip_vqa_q.py` | VQA safety questions, writes `results.csv` |
| `blip_vqa_fast.py` | Runs the image encoder (ViT) once and reuses it for all questions (`--check`, `--batch`) |
| `eval_blip.py` | Accuracy against your own ground truth (`ground_truth.csv`) |
| `pi_monitor.py` | Runs any command and logs temperature / CPU / RAM / throttling |
| `camera_monitor.py` | Continuous monitor: alerts if a person stays "lying" longer than N seconds |
| `run_all_cpu.bat` | Windows: runs every experiment on CPU only |

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Linux/Pi: source venv/bin/activate
pip install -r requirements.txt
```

On Raspberry Pi use **Raspberry Pi OS 64-bit** (`uname -m` should print `aarch64`).
If you want the GPU on a laptop, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/>.
The PyTorch and torchvision builds must use the same CUDA version.

## Usage

```bash
python blip_test_v2.py room.jpg               # captioning
python blip_test_v2.py room.jpg --quant       # int8 (CPU only)
python blip_vqa_v2.py room.jpg                # safety questions
python blip_vqa_fast.py room.jpg --check      # faster path, compares answers with the normal path

# measure RAM / CPU / temperature of a run (one row per run is added to pi_summary.csv)
python pi_monitor.py --label "vqa int8" -- python blip_vqa_v2.py room.jpg --quant

# accuracy against your own labels
python eval_blip.py --make-template room.jpg other.jpg
# fill the "answer" column (yes/no), then:
python eval_blip.py
```

To run on **CPU only** on a machine that has a GPU:
`set CUDA_VISIBLE_DEVICES=-1` (Windows CMD) or `export CUDA_VISIBLE_DEVICES=-1` (Linux).
`--quant` is ignored when the model runs on GPU.

## Results

Measured so far (laptop, one run each, rough numbers; not yet on the Raspberry Pi):

| Model | Device | Latency | RAM |
|---|---|---|---|
| BLIP captioning | Laptop CPU | ~1.0 s / image | ~1357 MB |
| BLIP captioning | Laptop GPU | ~0.14 - 0.35 s / image | ~1260 - 1330 MB |
| BLIP-VQA | Laptop GPU | ~0.11 - 0.18 s / question | ~1341 MB |

TODO (fill in with real measurements):

| Model | Device | Latency | RAM | CPU % | Pi temp | Runs on Pi? |
|---|---|---|---|---|---|---|
| BLIP fp32 | Raspberry Pi 4 | | | | | |
| BLIP int8 | Raspberry Pi 4 | | | | | |
| BLIP-VQA fp32 / int8 | Raspberry Pi 4 | | | | | |
| InstructBLIP (4-bit) | Laptop GPU | | | | | |

## Observations so far

- BLIP-VQA answers "yes" when someone is lying on the floor, but it detects **posture only**. It cannot tell resting from falling, so a duration condition (see `camera_monitor.py`) or another signal is needed.
- "Is there any object on the floor...?" answered "yes" whenever a person was lying down, so object questions should be specific (bag, cable, toy).
- Questions such as "is the floor clean?" and "how many people?" were unreliable.
- Only a handful of images have been checked so far. Accuracy numbers need ~10+ labelled images.

## Limitations

- Results depend on the images used and on my own labelling.
- Quantization (int8) can change answers, so compare answers before and after.
- Not a certified safety / medical alert system.

## Privacy

Do not commit photos of people or of your home. Images are excluded in `.gitignore`.
