import cv2
import argparse
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

def process_video(input_path, output_path, yolo_model="yolov8n.pt", conf_threshold=0.5):
    print(f"Loading YOLO model: {yolo_model}", flush=True)
    model = YOLO(yolo_model) 
    
    # Force the model to use CPU since there is no GPU/VRAM
    model.to('cpu')

    print("Initializing DeepSORT Tracker for CPU...", flush=True)
    # disabled embedder_gpu and half to run without VRAM
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        nms_max_overlap=1.0,
        max_cosine_distance=0.2,
        nn_budget=None,
        override_track_class=None,
        embedder="mobilenet", 
        half=False, # Must be False for CPU
        bgr=True,
        embedder_gpu=False # Set to false to avoid VRAM usage
    )

    print(f"Opening Video/Stream Source: {input_path}", flush=True)
    # cv2.VideoCapture natively supports web streams (like HLS, MJPEG, or direct MP4 URLs)
    # acting exactly like a fetch API for video streams.
    # If the input is a digit, treat it as a camera index (e.g. 0 for webcam)
    # We add cv2.CAP_DSHOW to prevent long hanging times on Windows
    if isinstance(input_path, str) and input_path.isdigit():
        cap = cv2.VideoCapture(int(input_path), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Cannot open stream or file {input_path}")
        return

    # Fetch video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # If the source is an API/live stream, FPS may sometimes report as 0. Default to 30.0.
    if fps == 0 or fps > 120 or fps < 0:
        fps = 30.0
        
    # If width/height are empty (can happen on some web APIs until first frame)
    if width == 0 or height == 0:
        ret, frame = cap.read()
        if ret:
            height, width = frame.shape[:2]
        else:
            print("Failed to read the first frame from the stream API.")
            return

    print(f"Stream initialized: {width}x{height} @ {fps}fps")

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    start_time = time.time()

    print("Starting processing... Press 'q' in the display window to stop.", flush=True)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of stream or stream disconnected.")
            break

        frame_count += 1
        
        # 1. Object Detection with YOLOv8 on CPU
        results = model(frame, verbose=False, device='cpu')[0]
        
        detections = []
        for det in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, class_id = det
            
            # We dynamically fetch the class name from YOLO to identify all objects
            class_name = model.names[int(class_id)]
            
            if conf > conf_threshold:
                w = x2 - x1
                h = y2 - y1
                # Format required by DeepSORT: [left, top, w, h], confidence, class_name
                detections.append(([x1, y1, w, h], conf, class_name))

        # 2. Tracking with DeepSORT
        # Pass the detections to DeepSORT to manage trajectories and IDs
        tracks = tracker.update_tracks(detections, frame=frame)

        # 3. Visualization
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            # We can retrieve the tracked object's class
            track_class = track.get_det_class() if track.get_det_class() else "Unknown"
            
            ltrb = track.to_ltrb() # Left, Top, Right, Bottom
            x1, y1, x2, y2 = map(int, ltrb)
            
            # Dynamic colors based on track ID
            color = (int((int(track_id) * 50) % 255), int((int(track_id) * 100) % 255), int((int(track_id) * 150) % 255))
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw track ID and the Object Class
            label = f"{track_class} ID: {track_id}"
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Calculate Real-time FPS
        elapsed_time = time.time() - start_time
        current_fps = frame_count / elapsed_time
        cv2.putText(frame, f"FPS: {current_fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Write the processed frame to output video
        out.write(frame)
        
        # Display the result
        cv2.imshow('CCTV API - YOLOv8 + DeepSORT Tracker (CPU)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Process interrupted by user.")
            break

    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Prevent ZeroDivision crash if frame_count is 0
    final_fps = frame_count / (time.time() - start_time) if frame_count > 0 else 0
    print(f"\nProcessing complete! ")
    print(f"Total frames processed: {frame_count}")
    print(f"Average processing FPS: {final_fps:.2f}")
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time CCTV API Multiple Object Tracking with YOLOv8 & DeepSORT")
    # For a live stream URL or webcam index (e.g., 0 for connected Pixel 8)
    parser.add_argument("--input", "-i", type=str, default="0", help="Camera index (0), Path, or API URL to CCTV video stream")
    parser.add_argument("--output", "-o", type=str, default="output_tracked.mp4", help="Path to save output video")
    parser.add_argument("--conf", "-c", type=float, default=0.4, help="YOLO confidence threshold")
    parser.add_argument("--model", "-m", type=str, default="yolov8n.pt", help="YOLO Model (n/s/m/l/x)")
    
    args = parser.parse_args()
    
    process_video(args.input, args.output, yolo_model=args.model, conf_threshold=args.conf)
