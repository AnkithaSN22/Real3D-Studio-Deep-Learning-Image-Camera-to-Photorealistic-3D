# Real3D Studio — Deep Learning Image & Camera to Photorealistic 3D

Real3D Studio converts any single 2D photograph or live camera feed into an interactive, photorealistic 3D scene that preserves the real person and their surroundings.

## How It Works (Deep Learning Pipeline)
1. **Monocular Deep Depth Estimation** (`engine/depth_estimator.py`):
   - Uses **Depth Anything V2** (`depth-anything/Depth-Anything-V2-Small-hf` for fast/live mode, `Depth-Anything-V2-Base-hf` for high detail) to estimate dense relative disparity.
   - Applies a fast RGB-guided filter so depth boundaries snap cleanly to hair, shoulders, faces, and surrounding objects.
   - Converts inverse depth to perspective-accurate camera-space Z coordinates with optional 3D person volume enhancement.
2. **Deep Person Segmentation & Occlusion Inpainting** (`engine/person_segmenter.py`):
   - Uses **YOLO Segmentation** (`yolo11n-seg`) to isolate people from their surroundings.
   - Inpaints occluded background RGB pixels and diffuses background-only depth behind the person's silhouette so side-angle orbiting reveals natural surroundings instead of black holes or stretched triangles.
3. **Occlusion-Aware 3D Reconstruction & Export** (`engine/reconstructor_3d.py`):
   - Unprojects pixels through pinhole camera intrinsics into a Three.js-ready 3D coordinate space centered around the person.
   - Culls stretched depth-jump triangles along silhouettes.
   - Maps the full-resolution original photograph as the UV texture and exports standard **`.glb`** (glTF 2.0) and **`.ply`** (colored point cloud) assets.
4. **Interactive Web Studio & Live Camera Mode** (`app.py`, `templates/index.html`, `static/js/viewer3d.js`):
   - **Image Upload**: Drag-and-drop or browse JPG/PNG/WEBP images.
   - **Camera / Webcam**: Browser camera snapshot, **Live Camera -> Real-Time 3D Stream**, or local OpenCV camera capture.
   - **3D Viewport**: Photorealistic Mesh, 3D Point Cloud, Wireframe overlay, True Photo vs. 3D Studio Shading toggle, and Auto-Parallax orbit.

## Setup & Run

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

> **Optional GPU Acceleration (NVIDIA RTX GPUs):**
> The pipeline runs on both CPU and CUDA GPUs automatically. If PyTorch currently reports CPU-only, installing a CUDA-enabled PyTorch build matching your driver speeds up live camera streaming and high-resolution reconstruction significantly.

## CLI Usage (`camera_3d.py`)

Convert an image directly to `.glb` and `.ply`:

```bash
python camera_3d.py --image path/to/photo.jpg --out outputs
```

Capture from a local webcam via OpenCV (`SPACE` to capture, `ESC` to cancel):

```bash
python camera_3d.py --camera 0 --out outputs
```

## Run Tests

```bash
python tests/test_pipeline.py
```
