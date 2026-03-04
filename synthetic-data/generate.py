#!/usr/bin/env python3
"""
Synthetic Tire Defect Dataset Generator — ComfyUI Backend
==========================================================
Generates annotated tire defect images for computer vision training.

For each clean tire image it:
  1. Generates a realistic defect mask (per class)
  2. Calls ComfyUI inpainting API (Flux Fill) to synthesise the defect
  3. Saves the defect image + YOLO label + visualisation with bounding box

Defect classes: cables(0), cut(1), holes(2), chunks(3), tear(4), deterioration(5)

Usage:
    python generate.py                          # Run everything from config.json
    python generate.py --dry-run                # Preview masks only, no API calls
    python generate.py --cameras tread inner    # Only specified camera angles
    python generate.py --classes holes cut      # Only specified defect classes
    python generate.py --num 2                  # Override generations per image/class
"""

import argparse
import copy
import io
import json
import math
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCRIPT_DIR    = Path(__file__).parent
WORKFLOW_FILE = SCRIPT_DIR / "comfyui_inpaint_workflow.json"

# Colour per class for visualisation bounding boxes (R, G, B)
CLASS_COLORS = {
    "cables":        (255, 165,   0),   # orange
    "cut":           (220,  20,  20),   # red
    "holes":         (  0, 210,  60),   # green
    "chunks":        ( 30, 120, 255),   # blue
    "tear":          (210,   0, 210),   # magenta
    "deterioration": (  0, 200, 220),   # cyan
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config() -> dict:
    with open(SCRIPT_DIR / "config.json") as f:
        return json.load(f)


def load_workflow() -> dict:
    with open(WORKFLOW_FILE) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# ComfyUI connection helpers
# ---------------------------------------------------------------------------

def check_comfyui_connection(api_url: str) -> bool:
    try:
        r = requests.get(f"{api_url}/system_stats", timeout=10)
        return r.status_code == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Mask generators — one per mask_type
# ---------------------------------------------------------------------------

def _margin(ref, pct=15):
    return int(ref * pct / 100)


def _generate_hole_mask(width: int, height: int, cfg: dict) -> Image.Image:
    """Small irregular ellipse — puncture hole."""
    ref = min(width, height)
    min_r = max(8, int(ref * cfg["min_radius_pct"] / 100))
    max_r = max(min_r + 4, int(ref * cfg["max_radius_pct"] / 100))
    rx = random.randint(min_r, max_r)
    ry = random.randint(min_r, max_r)
    mg = _margin(ref)
    cx = random.randint(mg + rx, width  - mg - rx)
    cy = random.randint(mg + ry, height - mg - ry)

    Y, X = np.ogrid[:height, :width]
    angles = np.arctan2(Y - cy, X - cx)
    irr = cfg.get("irregularity", 0.15)
    noise = irr * (
        np.sin(angles * random.randint(3, 7)) *
        np.cos(angles * random.randint(2, 5))
    )
    inside = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 < (1.0 - noise) ** 2
    arr = (inside * 255).astype(np.uint8)

    mask = Image.fromarray(arr)
    blur = max(2, int(ref * cfg["blur_pct"] / 100))
    return mask.filter(ImageFilter.GaussianBlur(blur))


def _generate_cut_mask(width: int, height: int, cfg: dict) -> Image.Image:
    """Thin rotated rectangle — sharp knife cut."""
    ref = min(width, height)
    length = random.randint(
        int(width * cfg["min_length_pct"] / 100),
        int(width * cfg["max_length_pct"] / 100),
    )
    cut_w = random.randint(
        max(2, int(ref * cfg["min_width_pct"] / 100)),
        max(3, int(ref * cfg["max_width_pct"] / 100)),
    )
    angle = math.radians(random.uniform(-cfg.get("angle_range", 45), cfg.get("angle_range", 45)))
    mg = _margin(ref)
    cx = random.randint(mg + length // 2, width  - mg - length // 2)
    cy = random.randint(mg + cut_w,       height - mg - cut_w)

    cos_a, sin_a = math.cos(angle), math.sin(angle)
    hl, hw = length / 2.0, cut_w / 2.0
    corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    pts = [
        (cx + x * cos_a - y * sin_a, cy + x * sin_a + y * cos_a)
        for x, y in corners
    ]

    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    blur = max(1, int(ref * cfg["blur_pct"] / 100))
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return mask


def _generate_strip_mask(width: int, height: int, cfg: dict) -> Image.Image:
    """Wide horizontal strip with jagged edges — exposed cables."""
    ref = min(width, height)
    length = random.randint(
        int(width * cfg["min_length_pct"] / 100),
        int(width * cfg["max_length_pct"] / 100),
    )
    strip_h = random.randint(
        int(ref * cfg["min_width_pct"] / 100),
        int(ref * cfg["max_width_pct"] / 100),
    )
    jitter = max(2, int(ref * cfg.get("edge_jitter_pct", 1.5) / 100))
    mg_x = _margin(width, 10)
    mg_y = _margin(ref)
    x0 = random.randint(mg_x, width - mg_x - length)
    cy = random.randint(mg_y + strip_h // 2, height - mg_y - strip_h // 2)

    n = 16
    step = length // n
    top_pts = [
        (x0 + i * step, cy - strip_h // 2 + random.randint(-jitter, jitter))
        for i in range(n + 1)
    ]
    bot_pts = [
        (x0 + i * step, cy + strip_h // 2 + random.randint(-jitter, jitter))
        for i in range(n + 1)
    ]
    polygon = top_pts + bot_pts[::-1]

    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    blur = max(2, int(ref * cfg["blur_pct"] / 100))
    return mask.filter(ImageFilter.GaussianBlur(blur))


def _generate_chunk_mask(width: int, height: int, cfg: dict) -> Image.Image:
    """Irregular convex polygon — missing rubber chunk."""
    ref = min(width, height)
    size = random.randint(
        int(ref * cfg["min_size_pct"] / 100),
        int(ref * cfg["max_size_pct"] / 100),
    )
    n_v = random.randint(cfg.get("n_vertices_min", 5), cfg.get("n_vertices_max", 9))
    mg = _margin(ref)
    cx = random.randint(mg + size, width  - mg - size)
    cy = random.randint(mg + size, height - mg - size)

    base_step = 2 * math.pi / n_v
    base_angles = sorted(
        i * base_step + random.uniform(-base_step * 0.25, base_step * 0.25)
        for i in range(n_v)
    )
    pts = []
    for a in base_angles:
        r = size * random.uniform(0.55, 1.0)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))

    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    blur = max(2, int(ref * cfg["blur_pct"] / 100))
    return mask.filter(ImageFilter.GaussianBlur(blur))


def _generate_tear_mask(width: int, height: int, cfg: dict) -> Image.Image:
    """Elongated shape with irregular edges — rubber tear."""
    ref = min(width, height)
    length = random.randint(
        int(ref * cfg["min_length_pct"] / 100),
        int(ref * cfg["max_length_pct"] / 100),
    )
    tear_w = random.randint(
        int(ref * cfg["min_width_pct"] / 100),
        int(ref * cfg["max_width_pct"] / 100),
    )
    angle = math.radians(random.uniform(-cfg.get("angle_range", 30), cfg.get("angle_range", 30)))
    mg = _margin(ref)
    cx = random.randint(mg + length // 2, width  - mg - length // 2)
    cy = random.randint(mg + tear_w,      height - mg - tear_w)

    cos_a, sin_a = math.cos(angle), math.sin(angle)
    n = 20
    pts = []
    for i in range(n + 1):
        t = i / n
        lx = (t - 0.5) * length
        ly = -tear_w / 2 + random.uniform(-tear_w * 0.35, tear_w * 0.35)
        pts.append((cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a))
    for i in range(n + 1):
        t = 1 - i / n
        lx = (t - 0.5) * length
        ly = tear_w / 2 + random.uniform(-tear_w * 0.35, tear_w * 0.35)
        pts.append((cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a))

    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    blur = max(2, int(ref * cfg["blur_pct"] / 100))
    return mask.filter(ImageFilter.GaussianBlur(blur))


def _generate_deterioration_mask(width: int, height: int, cfg: dict) -> Image.Image:
    """Multiple overlapping blobs — surface degradation."""
    ref = min(width, height)
    size = random.randint(
        int(ref * cfg["min_size_pct"] / 100),
        int(ref * cfg["max_size_pct"] / 100),
    )
    n_blobs = random.randint(cfg.get("n_blobs_min", 3), cfg.get("n_blobs_max", 6))
    mg = _margin(ref)
    cx = random.randint(mg + size, width  - mg - size)
    cy = random.randint(mg + size, height - mg - size)

    arr = np.zeros((height, width), dtype=np.float32)
    Y, X = np.ogrid[:height, :width]
    for _ in range(n_blobs):
        r  = random.randint(size // 3, size)
        bx = cx + random.randint(-size // 3, size // 3)
        by = cy + random.randint(-size // 3, size // 3)
        arr[((X - bx) ** 2 + (Y - by) ** 2) < r ** 2] = 255

    mask = Image.fromarray(arr.astype(np.uint8))
    blur = max(5, int(ref * cfg["blur_pct"] / 100))
    return mask.filter(ImageFilter.GaussianBlur(blur))


MASK_GENERATORS = {
    "hole":          _generate_hole_mask,
    "cut":           _generate_cut_mask,
    "strip":         _generate_strip_mask,
    "chunk":         _generate_chunk_mask,
    "tear":          _generate_tear_mask,
    "deterioration": _generate_deterioration_mask,
}


def generate_mask(defect_name: str, class_cfg: dict, width: int, height: int) -> Image.Image:
    mask_type = class_cfg["mask_type"]
    generator = MASK_GENERATORS.get(mask_type)
    if generator is None:
        raise ValueError(f"Unknown mask_type '{mask_type}' for class '{defect_name}'")
    return generator(width, height, class_cfg)


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(defect_name: str, camera_angle: str, config: dict) -> str:
    context  = config["camera_contexts"][camera_angle]
    fragment = config["defect_classes"][defect_name]["prompt"]
    # NOTE: No LoRA tag here — ComfyUI loads LoRA via the LoraLoader node in the workflow.
    return f"{context} with {fragment}"


# ---------------------------------------------------------------------------
# ComfyUI inpainting API
# ---------------------------------------------------------------------------

def _upload_image(api_url: str, img: Image.Image, filename: str) -> str:
    """Upload a PIL image to ComfyUI's input folder. Returns the server-assigned filename."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    r = requests.post(
        f"{api_url}/upload/image",
        files={"image": (filename, buf, "image/png")},
        data={"type": "input", "overwrite": "true"},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["name"]


def _poll_until_done(api_url: str, prompt_id: str, timeout: int = 300) -> dict:
    """Poll /history/<prompt_id> every second until the job completes."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = requests.get(f"{api_url}/history/{prompt_id}", timeout=10)
        r.raise_for_status()
        history = r.json()
        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            if status.get("completed") and "outputs" in entry:
                return entry
        time.sleep(1.0)
    raise TimeoutError(
        f"ComfyUI job {prompt_id} did not complete within {timeout}s. "
        "Check ComfyUI is not paused and the workflow has no errors."
    )


def _fetch_output_image(api_url: str, history_entry: dict) -> Image.Image:
    """Fetch the first output image from a completed ComfyUI history entry."""
    outputs = history_entry.get("outputs", {})
    for node_output in outputs.values():
        if "images" in node_output:
            img_info = node_output["images"][0]
            r = requests.get(
                f"{api_url}/view",
                params={
                    "filename": img_info["filename"],
                    "subfolder": img_info.get("subfolder", ""),
                    "type":     img_info.get("type", "output"),
                },
                timeout=30,
            )
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
    raise RuntimeError("No output images found in ComfyUI history entry.")


def call_inpaint_api(
    api_url: str,
    image_path: str,
    mask_img: Image.Image,
    prompt: str,
    settings: dict,
    seed: int = -1,
    workflow_template: dict = None,
) -> Image.Image:
    """Submit an inpainting job to ComfyUI and return the result as a PIL Image.

    Raises on any error (connection, HTTP, timeout) — caller gets fail-fast behaviour.
    """
    uid = uuid.uuid4().hex[:8]

    # 1. Upload source image and mask to ComfyUI's input folder
    src_img   = Image.open(image_path).convert("RGB")
    src_name  = _upload_image(api_url, src_img,             f"src_{uid}.png")
    mask_name = _upload_image(api_url, mask_img.convert("L"), f"mask_{uid}.png")

    # 2. Inject per-generation values into a fresh copy of the workflow template
    wf = copy.deepcopy(workflow_template)
    wf["5"]["inputs"]["text"]          = prompt
    wf["7"]["inputs"]["image"]         = src_name
    wf["8"]["inputs"]["image"]         = mask_name
    wf["11"]["inputs"]["guidance"]     = settings.get("distilled_cfg_scale", 3.5)
    wf["14"]["inputs"]["steps"]        = settings.get("steps", 30)
    wf["14"]["inputs"]["denoise"]      = settings.get("denoising_strength", 0.95)
    wf["15"]["inputs"]["noise_seed"]   = seed if seed != -1 else random.randint(0, 2**32 - 1)

    # 3. Submit workflow to ComfyUI queue
    client_id = str(uuid.uuid4())
    r = requests.post(
        f"{api_url}/prompt",
        json={"client_id": client_id, "prompt": wf},
        timeout=30,
    )
    r.raise_for_status()
    prompt_id = r.json()["prompt_id"]

    # 4. Poll until done
    timeout  = settings.get("timeout", 300)
    history  = _poll_until_done(api_url, prompt_id, timeout=timeout)

    # 5. Fetch and return result
    return _fetch_output_image(api_url, history)


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def get_bbox_from_mask(mask_img: Image.Image, threshold: int = 10):
    """Return pixel bounding box (x1, y1, x2, y2) from mask, or None if empty."""
    arr  = np.array(mask_img)
    rows = np.any(arr > threshold, axis=1)
    cols = np.any(arr > threshold, axis=0)
    if not rows.any():
        return None
    y_idx = np.where(rows)[0]
    x_idx = np.where(cols)[0]
    y1, y2 = int(y_idx[0]), int(y_idx[-1])
    x1, x2 = int(x_idx[0]), int(x_idx[-1])
    return x1, y1, x2, y2


def write_yolo_label(label_path: Path, class_id: int,
                     x1: int, y1: int, x2: int, y2: int,
                     img_w: int, img_h: int):
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    label_path.write_text(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def draw_visualization(image_path: Path, defect_name: str, class_id: int,
                       x1: int, y1: int, x2: int, y2: int, viz_path: Path):
    img   = Image.open(image_path).convert("RGB")
    draw  = ImageDraw.Draw(img)
    color = CLASS_COLORS.get(defect_name, (255, 255, 255))

    for offset in range(3):
        draw.rectangle(
            [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
            outline=color,
        )

    label_text = f"{class_id}:{defect_name}"
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    bbox_text = draw.textbbox((0, 0), label_text, font=font)
    tw = bbox_text[2] - bbox_text[0]
    th = bbox_text[3] - bbox_text[1]
    tag_x = max(0, x1)
    tag_y = max(0, y1 - th - 6)
    draw.rectangle([tag_x, tag_y, tag_x + tw + 8, tag_y + th + 4], fill=color)
    draw.text((tag_x + 4, tag_y + 2), label_text, fill=(0, 0, 0), font=font)

    img.save(viz_path)


# ---------------------------------------------------------------------------
# Output directory setup
# ---------------------------------------------------------------------------

def get_class_dirs(base: Path, camera: str, defect_name: str) -> dict:
    """Return and create the four output subdirs for a camera+class combination."""
    root = base / "output" / camera / defect_name
    dirs = {
        "images":         root / "images",
        "masks":          root / "masks",
        "labels":         root / "labels",
        "visualizations": root / "visualizations",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def write_dataset_yaml(output_dir: Path, config: dict):
    classes = config["defect_classes"]
    names   = [k for k, v in sorted(classes.items(), key=lambda x: x[1]["id"])]
    yaml_content = (
        f"path: {output_dir.resolve()}\n"
        f"train: images\n"
        f"val: images\n\n"
        f"nc: {len(names)}\n"
        f"names: {json.dumps(names)}\n"
    )
    (output_dir / "dataset.yaml").write_text(yaml_content)
    print(f"  Dataset YAML: {output_dir / 'dataset.yaml'}")


def get_image_files(directory: Path) -> list:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    return sorted(f for f in directory.iterdir() if f.suffix.lower() in exts)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_generation(config: dict, args):
    api_url   = config["comfyui_api_url"]
    settings  = config["flux_settings"]
    base_seed = config["generation"]["seed"]
    num_per   = args.num or config["generation"]["num_per_image_per_class"]

    cameras = args.cameras or config["camera_angles"]
    classes = args.classes or list(config["defect_classes"].keys())

    if args.dry_run:
        print("=== DRY RUN — generating mask previews only (no ComfyUI calls) ===\n")
        for camera in cameras:
            img_dir = SCRIPT_DIR / "input" / camera
            images  = get_image_files(img_dir)
            if not images:
                print(f"  [{camera}] No images found — skipping")
                continue
            img = Image.open(images[0]).convert("RGB")
            for defect_name in classes:
                class_cfg = config["defect_classes"][defect_name]
                dirs  = get_class_dirs(SCRIPT_DIR, camera, defect_name)
                mask  = generate_mask(defect_name, class_cfg, img.width, img.height)
                fname = f"preview_{camera}_{defect_name}.png"
                mask.save(dirs["masks"] / fname)
                bbox  = get_bbox_from_mask(mask)
                print(f"  [{camera}/{defect_name}] → output/{camera}/{defect_name}/masks/{fname}  bbox={bbox}")
        print()
        return

    # Verify ComfyUI is running
    print("Connecting to ComfyUI API...")
    if not check_comfyui_connection(api_url):
        print(f"ERROR: Cannot reach ComfyUI at {api_url}")
        print("       Start ComfyUI via Pinokio first, then re-run this script.")
        sys.exit(1)
    print("  Connected!")

    # Load workflow template once — reused for every generation
    workflow_template = load_workflow()
    print(f"  Workflow: {WORKFLOW_FILE.name}")
    print()

    generation_log = []
    total_ok = total_fail = 0

    for camera in cameras:
        img_dir = SCRIPT_DIR / "input" / camera
        images  = get_image_files(img_dir)
        if not images:
            print(f"[{camera}] No images found in {img_dir} — skipping\n")
            continue

        print(f"=== Camera: {camera}  ({len(images)} images) ===")

        for img_path in images:
            src_img = Image.open(img_path).convert("RGB")
            W, H    = src_img.width, src_img.height
            print(f"  Source: {img_path.name} ({W}x{H})")

            for defect_name in classes:
                class_cfg = config["defect_classes"][defect_name]
                class_id  = class_cfg["id"]
                prompt    = build_prompt(defect_name, camera, config)
                dirs      = get_class_dirs(SCRIPT_DIR, camera, defect_name)

                # Per-class denoising override
                class_settings = dict(settings)
                if "denoising_strength" in class_cfg:
                    class_settings["denoising_strength"] = class_cfg["denoising_strength"]

                for idx in range(num_per):
                    seed = base_seed if base_seed != -1 else random.randint(0, 2**32 - 1)

                    mask = generate_mask(defect_name, class_cfg, W, H)
                    bbox = get_bbox_from_mask(mask)
                    if bbox is None:
                        print(f"    [{defect_name} #{idx+1}] Empty mask — skipping")
                        continue

                    stem = f"{img_path.stem}_{defect_name}_{idx:03d}_s{seed}"

                    print(
                        f"    [{defect_name} #{idx+1}] "
                        f"Generating (seed={seed}, denoise={class_settings['denoising_strength']})...",
                        end="", flush=True,
                    )

                    try:
                        result_img = call_inpaint_api(
                            api_url, str(img_path), mask, prompt,
                            class_settings, seed, workflow_template,
                        )
                    except Exception as e:
                        total_fail += 1
                        print(f" FAILED: {e}")
                        continue

                    out_img  = dirs["images"]         / f"{stem}.png"
                    out_mask = dirs["masks"]          / f"{stem}_mask.png"
                    out_lbl  = dirs["labels"]         / f"{stem}.txt"
                    out_viz  = dirs["visualizations"] / f"{stem}_viz.png"

                    result_img.save(out_img)
                    mask.save(out_mask)
                    x1, y1, x2, y2 = bbox
                    write_yolo_label(out_lbl, class_id, x1, y1, x2, y2, W, H)
                    draw_visualization(out_img, defect_name, class_id, x1, y1, x2, y2, out_viz)

                    generation_log.append({
                        "camera":      camera,
                        "defect":      defect_name,
                        "class_id":    class_id,
                        "source":      img_path.name,
                        "seed":        seed,
                        "image":       f"output/{camera}/{defect_name}/images/{stem}.png",
                        "label":       f"output/{camera}/{defect_name}/labels/{stem}.txt",
                        "mask":        f"output/{camera}/{defect_name}/masks/{stem}_mask.png",
                        "bbox_pixels": [x1, y1, x2, y2],
                    })
                    total_ok += 1
                    print(" OK")

        print()

    # Write dataset YAML and generation log
    out_base = SCRIPT_DIR / "output"
    write_dataset_yaml(out_base, config)

    log_path = out_base / "generation_log.json"
    log_path.write_text(json.dumps(generation_log, indent=2))

    print(f"=== Done ===")
    print(f"  Generated : {total_ok}")
    print(f"  Failed    : {total_fail}")
    print(f"  Output    : {out_base}/<camera>/<class>/images|masks|labels|visualizations")
    print(f"  Log       : {log_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Synthetic Tire Defect Dataset Generator (ComfyUI)")
    parser.add_argument("--cameras", nargs="+",
                        choices=["tread", "out_sidewall", "in_sidewall", "inner"],
                        help="Camera angles to process (default: all)")
    parser.add_argument("--classes", nargs="+",
                        choices=["cables", "cut", "holes", "chunks", "tear", "deterioration"],
                        help="Defect classes to generate (default: all)")
    parser.add_argument("--num",  type=int,
                        help="Generations per image per class (overrides config)")
    parser.add_argument("--seed", type=int,
                        help="Fixed seed for reproducibility")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate mask previews only — no ComfyUI API calls")
    args = parser.parse_args()

    config = load_config()
    if args.seed is not None:
        config["generation"]["seed"] = args.seed

    run_generation(config, args)


if __name__ == "__main__":
    main()
