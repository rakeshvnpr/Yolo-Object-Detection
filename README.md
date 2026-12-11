# Smart Object Detection Using YOLO26

A ready-to-run beginner project for VS Code. It includes **20 sample images** and uses **YOLO26n**, the latest released Ultralytics YOLO model family at the time this project was prepared.

## What this project does

- Detects objects in all images inside `input_images/`
- Draws bounding boxes, class labels, and confidence scores
- Saves annotated images in `output/`
- Creates a CSV detection report
- Supports video-file and webcam detection

## Project folder

```text
YOLO26_Object_Detection_Project/
├── input_images/             # 20 included sample photos; add your own here
├── output/                   # Detection results are saved here
├── videos/                   # Put your video files here
├── main.py                   # Main program
├── requirements.txt          # Python packages
├── README.md                 # This guide
└── .gitignore
```

## Step 1 — Extract and open

1. Download the ZIP and choose **Extract All**.
2. Open VS Code.
3. Choose **File → Open Folder**.
4. Select `YOLO26_Object_Detection_Project`.
5. Open **Terminal → New Terminal**.

## Step 2 — Create a virtual environment (Windows PowerShell)

Run one command at a time:

```powershell
python -m venv yolo_env
.\yolo_env\Scripts\Activate.ps1
```

If PowerShell says script execution is disabled, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\yolo_env\Scripts\Activate.ps1
```

## Step 3 — Install the packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, press `Ctrl + Shift + P`, choose **Python: Select Interpreter**, and select the interpreter inside `yolo_env`.

## Step 4 — Run the project

```powershell
python main.py
```

The first run downloads the `yolo26n.pt` model weights. Keep the internet connected for this first run. The 20 included sample photos are already in `input_images/`.

## Step 5 — Check your results

Open the `output/` folder. You should see annotated images ending in `_detected.jpg` and a `detection_report.csv` file.

## Optional — Webcam detection

```powershell
python main.py --webcam
```

Press **Q** in the preview window to stop. The annotated recording is saved in `output/webcam_detection.mp4`.

## Optional — Video detection

1. Copy an MP4 video into the `videos/` folder.
2. Run this example:

```powershell
python main.py --video videos/sample.mp4
```

Replace `sample.mp4` with your exact video filename. Press **Q** to stop. The annotated recording is saved in `output/video_detection.mp4`.

## Add your own photos

Copy JPG, JPEG, PNG, BMP, or WEBP files into `input_images/`. Run `python main.py` again. The program processes all supported images in that folder.

## Change detection confidence

In `main.py`, change:

```python
CONFIDENCE = 0.25
```

For example, `0.50` makes detection more selective. Lower values may show more detections but can also increase false detections.

## Common errors

- **`No module named ultralytics`** — activate `yolo_env` and run `pip install -r requirements.txt`.
- **`No images found`** — make sure the photos are inside the project's `input_images` folder.
- **`python is not recognized`** — install Python and reopen VS Code.
- **Webcam not opening** — close apps using the camera and check Windows camera permissions.
- **Model download fails** — check internet access and run `python main.py` again.

## Important project note

This uses a pretrained general-purpose model. It can detect the classes learned by its pretrained dataset; the 20 sample photos are test inputs, **not a custom training dataset**. For custom training, you need labeled images and a YOLO dataset configuration.

## Model reference

Official Ultralytics YOLO26 documentation: https://docs.ultralytics.com/models/yolo26/

The model file `yolo26n.pt` is downloaded automatically by Ultralytics on first use. It is intentionally not bundled in this ZIP.
