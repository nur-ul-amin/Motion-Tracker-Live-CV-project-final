# Real-Time CPU Motion Tracker

This represents a fully configured Real-Time Object Tracking script utilizing YOLOv8 and DeepSORT, specifically optimized to run purely via CPU (bypassing any VRAM/GPU dependencies) and tracking moving objects directly from files or Web API CCTV Streams.

| Feature | Description |
| :--- | :--- |
| **🚀 CPU Optimized** | Fully optimized for systems without a dedicated GPU. Uses YOLOv8 on CPU and disables VRAM-heavy DeepSORT embeddings. |
| **📺 Multi-Source Support** | Supports local video files (`.mp4`, `.avi`) and live CCTV stream URLs (HLS, RTSP, MJPEG). |
| **🎯 Advanced Tracking** | Uses DeepSORT to maintain unique IDs for individuals even after occlusion or temporary exit from the frame. |
| **📊 Real-Time Metrics** | Displays real-time FPS and object counts directly on the video feed. |

## 🕹️ Navigation Flow

1.  **🚀 Initialization**: The script initializes the YOLOv8 model on the CPU and configures the DeepSORT tracker.
2.  **🎥 Stream Capture**: Opens the video source (file or URL) and retrieves metadata (FPS, resolution).
3.  **🧠 Logic Loop**:
    *   **Detection**: YOLOv8 identifies objects in each frame.
    *   **Tracking**: DeepSORT assigns and maintains IDs for detected objects.
    *   **Visualization**: Draws bounding boxes, IDs, and labels on the frame.
4.  **💾 Output**: Renders the processed frames to a display window and saves them to `output_tracked.mp4`.


## How to Execute

### 1. Using a Phone Webcam (e.g., Pixel 8)
To run this project as a live CCTV feed using your phone:
1. Connect your phone (e.g., Pixel 8) to your PC via USB.
2. Swipe down your notification shade and set the USB mode to **"Webcam"**.
3. Open your terminal in this project folder and run:
   ```bash
   python tracker.py --input 1
   ```
   *(Note: If your system doesn't have a built-in laptop camera, your phone might be index `0`. Try `python tracker.py --input 0` if `1` doesn't work).*

### 2. Using a Pre-Recorded Video File
To run the tracker on a local video file (like the included `people.mp4`):
```bash
python tracker.py --input people.mp4
```

### 3. Using a Wireless IP Camera Stream
If you are using an app like "IP Webcam" on your phone:
```bash
python tracker.py --input "http://192.168.x.x:8080/video"
```

> **Controls:** When the window is open, click on it and press **`q`** to stop the feed and exit the program.
