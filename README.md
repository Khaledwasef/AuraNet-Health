# AuraNet-Health

Vision-only monitor (RAM++ ONNX INT8).

Place am_plus_visual_384_int8.onnx and am_plus_tagging_head.pth next to story_monitor.py. Then run:

python3 -m venv .venv && source .venv/bin/activate && pip install torch torchvision onnxruntime opencv-python pillow timm transformers && python story_monitor.py
