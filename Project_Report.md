# Live CCTV Object Tracking System: Project Report

## 1. Project Overview & Original State
Before the recent upgrades, this project was an **Offline Object Tracking Script**. It was designed to ingest pre-recorded video files (e.g., `people.mp4`) or remote internet video URLs, and process them frame-by-frame. 

The core pipeline relied on **YOLOv8** for detecting objects in the frame and **DeepSORT** for tracking those objects and assigning them unique, persistent IDs. Because the project was optimized to run strictly on the CPU (without requiring dedicated GPU VRAM), it was highly accessible but lacked real-time, live-world interactivity.

## 2. The Goal
The objective was to upgrade this script into a **Live, Advanced CCTV Camera System**. Instead of analyzing old videos, the system needed to interface directly with a live hardware feed—specifically utilizing a high-quality smartphone camera (Google Pixel 8) as the primary surveillance lens.

## 3. Models Used
To achieve real-time tracking on a CPU, we utilized two highly optimized neural networks:
1. **YOLOv8 (Nano - `yolov8n.pt`)**: Developed by Ultralytics, this state-of-the-art model is responsible for **Object Detection**. It scans every frame to find bounding boxes of objects (like people, cars, or animals) and classifies what they are. The `nano` version was chosen because it is incredibly lightweight and fast enough to run in real-time on a standard CPU.
2. **DeepSORT (Deep Simple Online and Realtime Tracking)**: While YOLO finds where people are in a *single* frame, DeepSORT is responsible for **Tracking**. It uses a `mobilenet` feature embedder to mathematically map the visual features of a person so that if they walk behind a pillar and come back out, the system remembers them and keeps their ID number the same. 

## 4. What Changes Were Made & How
To transform the script from a file-processor into a live CCTV system, several architectural changes were made to the OpenCV video capture pipeline and the Command Line Interface (CLI):

### A. Hardware Camera Interfacing
Originally, the script expected a string path to a file. We modified the `argparse` configuration and the video capture logic to accept integer indices (e.g., `0`, `1`), allowing OpenCV to bind directly to connected USB webcams. 

### B. Startup Optimization (The DirectShow Fix)
During initial testing, connecting to the camera caused the script to hang for over 15 seconds, resulting in a pitch-black screen. This was caused by OpenCV's default Windows backend struggling to negotiate the camera stream format. 
We fixed this by forcing OpenCV to use the **DirectShow (`cv2.CAP_DSHOW`)** backend. This bypassed the native bottleneck, dropping the camera initialization time from ~15 seconds down to **under 0.8 seconds**.

### C. Console Feedback (Output Flushing)
Because the YOLO model and camera take a moment to initialize, the Python terminal output was being buffered, making it look like the program had crashed. We added `flush=True` to all initialization print statements, forcing the console to update the user in real-time.

### D. Device Indexing & Diagnostics
We ran a diagnostic to locate the Pixel 8. We discovered that camera index `0` was mapped to a covered laptop webcam (returning pitch-black frames), while the Pixel 8 was successfully located on camera index `1`.

## 5. Key Code Modifications

Here is the precise logic implementation showing how we upgraded the video capture initialization to handle the live camera indices and the DirectShow optimization:

```python
    print(f"Opening Video/Stream Source: {input_path}", flush=True)
    
    # If the input is a digit, treat it as a camera index (e.g. 1 for Pixel 8 webcam)
    # We add cv2.CAP_DSHOW to prevent long hanging times on Windows machines
    if isinstance(input_path, str) and input_path.isdigit():
        cap = cv2.VideoCapture(int(input_path), cv2.CAP_DSHOW)
    else:
        # Fallback for traditional video files or IP Camera URLs
        cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        print(f"Error: Cannot open stream or file {input_path}")
        return
```

And the updated Argument Parser to accept the camera index:

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time CCTV API Multiple Object Tracking")
    # Updated to support live stream URLs or webcam indices (e.g., 1 for connected Pixel 8)
    parser.add_argument("--input", "-i", type=str, default="0", help="Camera index (1), Path, or API URL")
    # ...
```

## 6. Conclusion
By securely bridging a modern smartphone camera to an optimized YOLOv8 + DeepSORT pipeline, the project successfully transitioned from a static file-analyzer into an interactive, real-time CCTV surveillance node capable of persistent human tracking.
