# Plan: Migrate Synthetic Tire Defect Generator to ComfyUI
# (Corrected Architecture — Flux Fill + SamplerCustomAdvanced)

## What Changes

The current pipeline calls Forge WebUI (`/sdapi/v1/img2img`).
The new pipeline calls ComfyUI (`/prompt` + HTTP polling) with a Flux Fill inpainting workflow JSON.
Everything else stays the same: mask generation, YOLO labels, folder structure, bounding boxes.

**`start.js` is NOT modified** — it already launches ComfyUI correctly.
`generate.py` is a standalone script, not wired into the Pinokio launcher.

---

## Corrections vs Original Plan

| Issue | Original Plan | Corrected |
|-------|--------------|-----------|
| Model loader node | `CheckpointLoaderSimple` | `UNETLoader` + `DualCLIPLoader` + `VAELoader` |
| Model file | `flux1-dev-fp8.safetensors` (checkpoints/) | `flux1-fill-dev.safetensors` (diffusion_models/) |
| Sampler node | `KSampler` | `SamplerCustomAdvanced` |
| Guidance node | `FluxGuidance` → KSampler | `FluxGuidance` → `BasicGuider` → `SamplerCustomAdvanced` |
| Wait mechanism | WebSocket (`websocket-client` not installed) | HTTP polling on `/history/<prompt_id>` |
| LoRA in prompt | `<lora:name:weight>` tag in prompt string | Stripped — handled by `LoraLoader` node |
| `start.js` | "Modify to launch ComfyUI" | Untouched (already correct) |
| `switch_model()` | Called before every run | Removed entirely (model embedded in workflow) |
| Config location | Modify root `config.json` | New `synthetic-data/config.json` |

---

## Architecture Overview

```
generate.py
  │
  ├─ generate_mask()          ← unchanged (PIL/NumPy per-class shapes)
  ├─ build_prompt()           ← CHANGED: remove <lora:...> tag from output
  ├─ call_inpaint_api()       ← REWRITE: Forge REST → ComfyUI HTTP polling
  │     │
  │     ├─ upload source image    POST /upload/image → returns filename
  │     ├─ upload mask image      POST /upload/image → returns filename
  │     ├─ inject into workflow   deep-copy template, set filenames/prompt/seed/denoise
  │     ├─ submit job             POST /prompt → prompt_id
  │     ├─ poll for completion    GET /history/<prompt_id> every 1s until done
  │     └─ fetch result           GET /view?filename=...&type=output → PIL Image
  │
  └─ save image, mask, YOLO label, visualization  ← unchanged
```

---

## ComfyUI API Flow

```
1. Upload images:  POST http://127.0.0.1:8188/upload/image
                   multipart: image=<bytes>, type="input", overwrite="true"
                   → returns { "name": "filename.png", ... }

2. Submit job:     POST http://127.0.0.1:8188/prompt
                   body: { "client_id": "<uuid4>", "prompt": <workflow_dict> }
                   → returns { "prompt_id": "<id>", ... }

3. Poll result:    GET  http://127.0.0.1:8188/history/<prompt_id>
                   → returns {} while running
                   → returns { "<prompt_id>": { "outputs": {...} } } when done

4. Fetch image:    GET  http://127.0.0.1:8188/view?filename=<name>&subfolder=&type=output
                   → raw PNG bytes
```

---

## Flux Fill Inpainting Workflow (ComfyUI Node Graph)

Uses `flux1-fill-dev.safetensors` — the dedicated Flux inpainting model (diffusion_models/).
Requires separate text encoders and VAE (not bundled in a single checkpoint).

```
[1]  UNETLoader
       unet_name:    "flux1-fill-dev.safetensors"
       weight_dtype: "fp8_e4m3fn"       ← quantize on load to save VRAM (~11GB vs 22GB)
       → MODEL

[2]  DualCLIPLoader
       clip_name1: "t5xxl_fp16.safetensors"
       clip_name2: "clip_l.safetensors"
       type:       "flux"
       → CLIP

[3]  VAELoader
       vae_name: "ae.safetensors"
       → VAE

[4]  LoraLoader
       model:          [1.MODEL]
       clip:           [2.CLIP]
       lora_name:      "tirecrack-000002.safetensors"   ← in loras/ root (not subdirectory)
       strength_model: 0.85
       strength_clip:  0.85
       → MODEL, CLIP

[5]  CLIPTextEncode  (positive)
       text: "<prompt>"    ← injected per generation (NO LoRA tag)
       clip: [4.CLIP]
       → CONDITIONING

[6]  CLIPTextEncode  (negative, empty for Flux)
       text: ""
       clip: [4.CLIP]
       → CONDITIONING

[7]  LoadImage  (source tire image)
       image: "<uploaded filename>"    ← injected per generation
       → IMAGE

[8]  LoadImage  (mask)
       image: "<uploaded filename>"    ← injected per generation
       → IMAGE

[9]  ImageToMask
       image:   [8.IMAGE]
       channel: "red"          ← grayscale mask: any channel works
       → MASK

[10] InpaintModelConditioning
       positive: [5.CONDITIONING]
       negative: [6.CONDITIONING]
       vae:      [3.VAE]
       pixels:   [7.IMAGE]
       mask:     [9.MASK]
       → POSITIVE, NEGATIVE, LATENT     (latent has noise mask embedded)

[11] FluxGuidance
       conditioning: [10.POSITIVE]
       guidance:     3.5          ← injected per generation (distilled_cfg_scale)
       → CONDITIONING

[12] BasicGuider
       model:        [4.MODEL]
       conditioning: [11.CONDITIONING]
       → GUIDER

[13] KSamplerSelect
       sampler_name: "euler"
       → SAMPLER

[14] BasicScheduler
       model:     [4.MODEL]
       scheduler: "simple"
       steps:     30             ← injected per generation
       denoise:   0.95           ← injected per class (denoising_strength)
       → SIGMAS

[15] RandomNoise
       noise_seed: <seed>        ← injected per generation
       → NOISE

[16] SamplerCustomAdvanced
       noise:        [15.NOISE]
       guider:       [12.GUIDER]
       sampler:      [13.SAMPLER]
       sigmas:       [14.SIGMAS]
       latent_image: [10.LATENT]   ← index 2 of InpaintModelConditioning
       → output (LATENT)

[17] VAEDecode
       samples: [16.output]
       vae:     [3.VAE]
       → IMAGE

[18] SaveImage
       images:          [17.IMAGE]
       filename_prefix: "tire_defect"
       → saved to ComfyUI output/
```

---

## Model Files (Actual Locations in ComfyUI)

| File | Location |
|------|----------|
| `flux1-fill-dev.safetensors` | `app/models/diffusion_models/` |
| `t5xxl_fp16.safetensors` | `app/models/clip/` |
| `clip_l.safetensors` | `app/models/clip/` |
| `ae.safetensors` | `app/models/vae/` |
| `tirecrack-000002.safetensors` | `app/models/loras/` (move from loras/tirecrack/ subdirectory) |

---

## Files Created / Modified

| File | Action | Description |
|------|--------|-------------|
| `synthetic-data/comfyui_inpaint_workflow.json` | CREATE | Workflow template with placeholder values injected at runtime |
| `synthetic-data/generate.py` | CREATE | Migrated from Forge: rewritten `call_inpaint_api()`, fixed `build_prompt()`, removed `switch_model()` |
| `synthetic-data/config.json` | CREATE | ComfyUI URL, model names, defect classes (copy of root config with API URL changed) |
| `start.js` | **UNTOUCHED** | Already launches ComfyUI correctly |

---

## synthetic-data/config.json Changes vs Root config.json

```json
{
  "comfyui_api_url": "http://127.0.0.1:8188",    ← was "forge_api_url"
  "model": "flux1-fill-dev.safetensors",          ← was "flux1-dev-fp8"
  "unet_weight_dtype": "fp8_e4m3fn",              ← NEW: UNETLoader quantisation
  "clip": {                                        ← NEW: separate text encoders
    "clip1": "t5xxl_fp16.safetensors",
    "clip2": "clip_l.safetensors"
  },
  "vae": "ae.safetensors",                        ← NEW: separate VAE
  "lora": { "name": "tirecrack-000002", "weight": 0.85 },
  "flux_settings": {
    "steps": 30,
    "distilled_cfg_scale": 3.5,
    "denoising_strength": 0.95,
    "timeout": 300
    // REMOVED: sampler_name, cfg_scale, mask_blur, inpainting_fill,
    //          inpaint_full_res, inpaint_full_res_padding, width, height
  }
}
```

---

## generate.py Changes Summary

| Function | Change |
|----------|--------|
| `check_forge_connection` | → `check_comfyui_connection` using `/system_stats` endpoint |
| `switch_model` | **REMOVED** — ComfyUI embeds model in workflow, no runtime switching |
| `build_prompt` | Strip `<lora:name:weight>` tag — LoRA handled by node, not prompt |
| `_path_to_b64`, `_pil_to_b64` | **REMOVED** — replaced by `_upload_image` |
| `call_inpaint_api` | **REWRITTEN** — upload → inject workflow → POST /prompt → poll → GET /view |
| `run_generation` | Use `comfyui_api_url`, load `workflow_template` once, fail fast on error |
| All mask generators | **UNCHANGED** |
| All annotation helpers | **UNCHANGED** |
| Output directory helpers | **UNCHANGED** |
| CLI (`main`) | **UNCHANGED** |

---

## Pre-flight Checklist (Before Running)

- [ ] `app/models/loras/tirecrack-000002.safetensors` exists (move from `loras/tirecrack/`)
- [ ] ComfyUI is running (`python main.py` from `app/`) and accessible at port 8188
- [ ] `synthetic-data/input/tread/` contains real tire tread images
- [ ] Test with: `python synthetic-data/generate.py --cameras tread --classes holes --num 1`

---

## Implementation Steps (in order)

1. Move `app/models/loras/tirecrack/tirecrack-000002.safetensors` → `app/models/loras/`
2. Create `synthetic-data/config.json`
3. Create `synthetic-data/comfyui_inpaint_workflow.json`
4. Create `synthetic-data/generate.py`
5. Copy input images from `stable-diffusion-webui-forge.git/synthetic-data/input/` to `synthetic-data/input/`
6. Start ComfyUI via Pinokio
7. Test: `python synthetic-data/generate.py --cameras tread --classes holes --num 1`
8. Verify PNG output and YOLO label quality
