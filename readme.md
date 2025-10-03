# Diffusion Dissection Lab (simple)

What it is  
Tiny demo that saves denoising steps (images + trace.json) so you can scrub how Stable Diffusion works.

Requirements
- Python 3.11
- macOS (CPU is fine)

Setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "torch>=2.4,<2.6" torchvision torchaudio diffusers transformers accelerate safetensors pillow numpy
```

Make a trace (CPU)

Quick 10‑step:
```bash
PYTHONNOUSERSITE=1 .venv/bin/python internal/trace_sd.py \
  --prompt "moody neon portrait, film grain" \
  --steps 10 --cfg 5.5 --seed 123 \
  --width 448 --height 448 \
  --outdir out/run_cpu --device cpu --threads 4
```

Longer 40‑step (comic style, vertical):
```bash
PYTHONNOUSERSITE=1 .venv/bin/python internal/trace_sd.py \
  --prompt "dynamic inked comic panel, heroic character, full body, dramatic foreshortening, bold black linework, high-contrast inking, cel shading, speed lines, halftone dots, screen tones, limited palette, dramatic rim light, city rooftop at night" \
  --negative-prompt "photorealistic, 3d render, soft focus, watercolor, pastel, low contrast, text, watermark, signature" \
  --steps 40 --cfg 6.5 --seed 777 \
  --width 448 --height 640 \
  --sampler euler \
  --outdir out/comic_euler40 --device cpu --threads 4
```

View the trace

Option A (URL):
```bash
python3 -m http.server -d . 8000
# open http://localhost:8000/web/ and load: /out/run_cpu/trace.json
```

Option B (offline):
- Open web/index.html
- Click “Load Folder” and pick the run folder (e.g., out/run_cpu)
