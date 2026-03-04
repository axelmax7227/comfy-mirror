# Synthetic Tire Defect Dataset Generator

## What This Does

This pipeline automatically generates a labeled synthetic dataset of tire defect images for training a computer vision model (YOLO). It takes clean real tire photos as input and uses AI inpainting (Flux Fill) to paint realistic defects onto them. Every generated image comes with a bounding box, a YOLO label file, the defect mask, and a visualization — everything a detector needs for training.

---

## Project Architecture

```
comfy.git/
│
├── app/                          # ComfyUI installation (the AI engine)
│   ├── main.py                   # Start ComfyUI server (port 8188)
│   ├── models/
│   │   ├── diffusion_models/
│   │   │   └── flux1-fill-dev.safetensors   ← Flux Fill inpainting model (22GB)
│   │   ├── clip/
│   │   │   ├── t5xxl_fp16.safetensors       ← T5-XXL text encoder
│   │   │   └── clip_l.safetensors           ← CLIP-L text encoder
│   │   ├── vae/
│   │   │   └── ae.safetensors               ← Flux VAE
│   │   └── loras/
│   │       └── tirecrack-000002.safetensors ← LoRA fine-tuned on tire defects
│   └── env/                      # Python virtual environment (shared)
│
├── synthetic-data/               # The generation pipeline (this folder)
│   ├── generate.py               # Main script — runs the whole pipeline
│   ├── config.json               # Settings: models, defect classes, generation params
│   ├── comfyui_inpaint_workflow.json  # ComfyUI node graph (18 nodes)
│   ├── input/                    # Real clean tire photos (source images)
│   │   ├── tread/                # Tire tread surface photos
│   │   ├── inner/                # Inner liner photos
│   │   ├── in_sidewall/          # Inner sidewall photos
│   │   └── out_sidewall/         # Outer sidewall photos
│   └── output/                   # All generated data (created automatically)
│       ├── dataset.yaml          # YOLO dataset config
│       ├── generation_log.json   # Full metadata for every generated image
│       └── <camera>/<class>/
│           ├── images/           # Generated defect images (.png)
│           ├── masks/            # Binary defect masks (.png)
│           ├── labels/           # YOLO annotation files (.txt)
│           └── visualizations/   # Images with bounding boxes drawn (.png)
│
├── start.js                      # Pinokio launcher — starts ComfyUI
└── install.js                    # Pinokio installer
```

---

## How Synthetic Data Generation Works

The pipeline has three stages that happen automatically for every image:

### Stage 1 — Mask Generation (Python, CPU)

A defect mask is generated programmatically using NumPy and PIL. No AI is involved here — it is pure math. The mask is a grayscale image where **white pixels = inpaint this area** (the defect) and **black pixels = leave this alone**.

Each defect class has its own mask shape algorithm:

| Class | Shape Algorithm | What it looks like |
|-------|----------------|-------------------|
| `holes` | Irregular ellipse with boundary noise | Round puncture hole |
| `cut` | Thin rotated rectangle | Sharp straight incision |
| `cables` | Wide jagged strip with noisy edges | Exposed steel belt |
| `chunks` | Random convex polygon | Missing rubber piece |
| `tear` | Elongated shape with irregular edges | Ripped rubber flap |
| `deterioration` | Multiple overlapping blobs | Surface degradation area |

Size, position, angle, and shape irregularity are all randomised within the bounds defined in `config.json` for each class.

### Stage 2 — AI Inpainting (ComfyUI + Flux Fill)

The script calls the ComfyUI API to synthesise a photorealistic defect inside the masked area.

**API flow:**

```
1. Upload source image     →  POST /upload/image  →  returns "tread000.png"
2. Upload mask image       →  POST /upload/image  →  returns "mask_a3f2b1.png"
3. Inject into workflow    →  deep-copy template, set filenames, prompt, seed, denoise
4. Submit to queue         →  POST /prompt        →  returns prompt_id
5. Poll for completion     →  GET  /history/{id}  →  wait until outputs appear
6. Download result         →  GET  /view?filename=tire_defect_00001_.png
```

**Why HTTP polling instead of WebSocket:** the `websocket-client` package is not in the ComfyUI venv, and HTTP polling on `/history` is simpler and equally reliable for sequential batch generation.

### Stage 3 — Annotation (Python, CPU)

From the mask that was generated in Stage 1 (before any AI), the pipeline computes the bounding box and writes the YOLO label:

```
mask  →  find white pixel extents  →  (x1, y1, x2, y2) in pixels
      →  normalise to [0,1]         →  YOLO format: class cx cy w h
      →  write .txt label file
      →  draw coloured bbox on image for visual check
```

Because the mask is computed first, the bounding box is **always exact** — it comes from the same shape that was inpainted, not from a post-hoc detection.

---

## The ComfyUI Workflow (18 Nodes)

This is the node graph inside `comfyui_inpaint_workflow.json`. It runs entirely inside ComfyUI when a job is submitted.

```
 Model loading
 ─────────────
 [1] UNETLoader          flux1-fill-dev.safetensors (fp8, ~11GB VRAM)
 [2] DualCLIPLoader      t5xxl_fp16 + clip_l  →  text encoders for Flux
 [3] VAELoader           ae.safetensors        →  image encoder/decoder
 [4] LoraLoader          tirecrack-000002      →  applies defect LoRA to model + clip

 Text conditioning
 ─────────────────
 [5] CLIPTextEncode      positive prompt  (e.g. "tire puncture hole defect...")
 [6] CLIPTextEncode      negative prompt  (empty — Flux does not use negatives)

 Image & mask loading
 ────────────────────
 [7] LoadImage           source tire photo (uploaded by generate.py)
 [8] LoadImage           defect mask PNG   (uploaded by generate.py)
 [9] ImageToMask         converts mask image → mask tensor (red channel, 0–1)

 Inpaint conditioning
 ────────────────────
[10] InpaintModelConditioning    merges image + mask into conditioned latents
                                  noise_mask: true  ← required for Flux Fill

 Guidance & sampling
 ───────────────────
[11] FluxGuidance        applies distilled guidance scale (3.5) to conditioning
[12] BasicGuider         wraps model + conditioning into a guider object
[13] KSamplerSelect      selects "euler" sampler
[14] BasicScheduler      "simple" schedule, 30 steps, denoise strength per class
[15] RandomNoise         random seed  (set per generation)
[16] SamplerCustomAdvanced   runs the actual diffusion sampling

 Output
 ──────
[17] VAEDecode           latent → pixel image
[18] SaveImage           saves to ComfyUI output/ folder
```

**Why SamplerCustomAdvanced instead of KSampler:** Flux Fill works best with explicit noise control. `SamplerCustomAdvanced` gives direct access to noise injection, guider, and schedule — the standard approach in community Flux Fill workflows.

---

## Defect Classes

Six defect types, each with a unique YOLO class ID:

| ID | Name | Mask Type | Camera Angles |
|----|------|-----------|---------------|
| 0 | cables | strip | all |
| 1 | cut | cut | all |
| 2 | holes | hole | all |
| 3 | chunks | chunk | all |
| 4 | tear | tear | all |
| 5 | deterioration | deterioration | all |

Four camera angles are supported: `tread`, `inner`, `in_sidewall`, `out_sidewall`. Each has its own text context fed into the prompt so the AI understands which part of the tire it is inpainting.

---

## Running the Generator

**Prerequisites:** ComfyUI must be running (start it via Pinokio) before running `generate.py`.

```bash
# Activate the ComfyUI Python environment
source app/env/bin/activate

# Test: 1 image, holes only, tread camera
python synthetic-data/generate.py --cameras tread --classes holes --num 1

# All cameras, all classes, 3 generations per source image (default)
python synthetic-data/generate.py

# Only holes and cuts, tread only, 5 per image
python synthetic-data/generate.py --cameras tread --classes holes cut --num 5

# Preview masks only — no AI calls, instant
python synthetic-data/generate.py --dry-run

# Fixed seed for reproducible results
python synthetic-data/generate.py --seed 42
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--cameras` | all 4 | Which camera angles to process |
| `--classes` | all 6 | Which defect classes to generate |
| `--num` | 3 (from config) | Generations per source image per class |
| `--seed` | random | Fix random seed for reproducibility |
| `--dry-run` | off | Generate and save masks only, skip AI |

---

## Output Structure

For every successful generation, four files are written:

```
output/tread/holes/
├── images/        tread000_holes_000_s1724000578.png   ← the AI-generated defect image
├── masks/         tread000_holes_000_s1724000578_mask.png  ← the binary mask
├── labels/        tread000_holes_000_s1724000578.txt   ← YOLO: "2 0.609 0.274 0.061 0.090"
└── visualizations/ tread000_holes_000_s1724000578_viz.png  ← image with bbox drawn
```

Filename format: `{source_stem}_{class}_{index:03d}_s{seed}.png`

The root `output/` folder also contains:
- `dataset.yaml` — drop this into YOLO training to point at the dataset
- `generation_log.json` — JSON record of every generation with paths, bbox pixels, seed

---

## Key Configuration (`synthetic-data/config.json`)

```jsonc
{
  "comfyui_api_url": "http://127.0.0.1:8188",  // ComfyUI server address

  "lora": { "name": "tirecrack-000002", "weight": 0.85 },  // LoRA applied in node [4]

  "generation": {
    "num_per_image_per_class": 3,   // how many outputs per source photo per class
    "seed": -1                       // -1 = random each time
  },

  "flux_settings": {
    "steps": 30,                    // diffusion steps (more = slower but better)
    "distilled_cfg_scale": 3.5,     // Flux guidance strength (node [11])
    "denoising_strength": 0.95,     // global default (overridden per class below)
    "timeout": 300                  // seconds to wait before failing a job
  },

  "defect_classes": {
    "holes": {
      "denoising_strength": 0.93,   // per-class override
      "prompt": "tire puncture hole defect, round hole through rubber..."
      // ... mask shape parameters (radius, blur, irregularity)
    }
  }
}
```

---

## Tuning Tips

**Image quality is poor:**
- Increase `steps` from 30 to 40–50 (slower but sharper)
- Try `denoising_strength` 0.90–0.98 per class
- Adjust `distilled_cfg_scale` — lower (2.5) for subtler defects, higher (5.0) for stronger

**Defect is too large / too small:**
- Adjust `min_radius_pct` / `max_radius_pct` (holes), `min_size_pct` / `max_size_pct` (others)
- All size parameters are percentages of the image's shorter dimension

**LoRA is too strong / too subtle:**
- Change `lora.weight` in config.json (0.6–0.9 typical range)
- Also adjustable in `comfyui_inpaint_workflow.json` node [4]: `strength_model` / `strength_clip`

**Generation is slow:**
- The model loads once per ComfyUI session — first job is slow (~30s model load), subsequent jobs are fast
- Reduce `steps` to 20 for speed at some quality cost
