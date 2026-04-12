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


## How to execute

Launch your environment's terminal and track the bundled video (or your respective proxy url feed):

```bash
python tracker.py --input people.mp4
```
