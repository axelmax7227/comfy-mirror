  Step 1 — Start ComfyUI (via Pinokio)                                                                                                                                                                                
                                                                  
  Open Pinokio and click Start on the ComfyUI launcher. Wait until you see it say the server is running. You can verify it's up with:                                                                                 
                                                                   
  curl http://127.0.0.1:8188/system_stats
  You should see a JSON response with GPU info. If you get an error, ComfyUI is not running yet.

  ---
  Step 2 — Go to the project folder

  cd /home/maska/pinokio/api/comfy.git

  ---
  Step 3 — Run a quick test first (1 image, no waiting long)

  app/env/bin/python synthetic-data/generate.py --cameras tread --classes holes --num 1

  Expected output:
  Connecting to ComfyUI API...
    Connected!
    Workflow: comfyui_inpaint_workflow.json

  === Camera: tread  (1 images) ===
    Source: tread000.png (1024x1024)
      [holes #1] Generating (seed=..., denoise=0.93)... OK

  === Done ===
    Generated : 1

  ---
  Step 4 — Check what was generated

  find synthetic-data/output -type f | sort

  You'll see 4 files per generation: the image, mask, label, and visualization.

  ---
  Step 5 — Run the full generation when ready

  # All 6 classes, all 4 cameras, 3 images each
  app/env/bin/python synthetic-data/generate.py

  Or be selective:

  # Holes only, tread only, 10 images
  app/env/bin/python synthetic-data/generate.py --cameras tread --classes holes --num 10

  # Multiple classes, one camera
  app/env/bin/python synthetic-data/generate.py --cameras tread --classes holes cut chunks --num 5

  # Fixed seed (reproducible results)
  app/env/bin/python synthetic-data/generate.py --seed 42 --classes holes --num 3

  ---
  Useful extras

  # Preview masks only — instant, no ComfyUI needed, sanity check
  app/env/bin/python synthetic-data/generate.py --dry-run

  # Watch it run in real time with timestamps
  app/env/bin/python synthetic-data/generate.py --cameras tread --classes holes --num 3 2>&1 | ts

  # Count how many images have been generated so far
  find synthetic-data/output -name "*.png" -path "*/images/*" | wc -l

  ---
  If something goes wrong

  # Check ComfyUI is still alive
  curl http://127.0.0.1:8188/system_stats

  # See the ComfyUI logs
  cat logs/api/latest

  The script fails fast on any error and prints the full traceback, so you'll know exactly what went wrong.
