# Real-Time CPU Motion Tracker

This represents a fully configured Real-Time Object Tracking script utilizing YOLOv8 and DeepSORT, specifically optimized to run purely via CPU (bypassing any VRAM/GPU dependencies) and tracking moving objects directly from files or Web API CCTV Streams.

## Features Added

*   **100% CPU Operation:** Completely disabled implicit CUDA or Torch GPU VRAM requirements. The application forces YOLO processing to standard computation and disables Half-Precision Embeddings inside DeepSORT, optimizing tracking algorithms exclusively for systems without discrete graphics cards.
*   **Live Web CCTV Support:** Refactored the core logic to treat OpenCV natively as a 'Fetch API'. Instead of exclusively utilizing local mp4 downloads, you can feed direct remote IP Camera streams, HLS Web URLs (`.m3u8`), or typical `.mjpg` formats directly through the command line to track targets anywhere globally.
*   **Dynamic Full-Class Tracking:** DeepSORT integration was modified to track not only 'class 0' humans but intelligently cross-reference YOLO's neural-name dictionary to track, box, and tag **any object class** identified by the AI system simultaneously.

## Navigation Flow (`tracker.py`)

1.  **Dependency Alignment:** Before launching, the workspace is pip-activated targeting explicitly the CPU indices of `torch` and `torchvision`.
2.  **Environment Initialization:** `YOLO(yolov8n.pt)` loads the tracking weights in standard memory. The customized `DeepSORT()` algorithm is instantiated strictly without the GPU flag.
3.  **Frame Capture:** `cv2.VideoCapture` catches the live video URL stream or file passed by the user flag.
4.  **Inference & Tracking Matrix:** Frames are individually processed by YOLO, retrieving dynamic objects logic. Custom metrics translate those specific bounding boxes with neural class IDs directly into DeepSORT detection pools arrays. 
5.  **Output Feed:** Tracking metrics are drawn atop the array outputs in real-time. Finally, the GUI is launched allowing viewing while silently logging a localized `output_tracked.mp4` save log.

## How to execute

Launch your environment's terminal and track the bundled video (or your respective proxy url feed):

```bash
python tracker.py --input people.mp4
```
