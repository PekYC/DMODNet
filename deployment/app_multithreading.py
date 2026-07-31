import cv2
import imageio
import time
import os
import torch 
import torch.multiprocessing as mp
import numpy as np
from flask import Flask, request, Response, render_template, redirect
from werkzeug.utils import secure_filename
import tempfile
from main import DMODNet
from components.sort import Sort
from components.binarizer import binarizer
from components.morpher import closer


app = Flask(__name__)

# Local Storage stuff
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template("index.html", video_name=None)

@app.route("/process", methods=["POST"])
def process_video_form():
    if "video_file" not in request.files:
        return redirect(request.url)
    
    file = request.files["video_file"]
    if file.filename == "":
        return redirect(request.url)
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        num_layers = request.form.get("num_layers", "20")
        num_frames = request.form.get("num_frames", "11")
        interval = request.form.get("interval", "2")

        return render_template("index.html", video_name=filename, 
                               layers=num_layers, frames=num_frames, interval=interval)


# Display original video
def gen_orig(video_path):
    reader = imageio.get_reader(video_path)

    for frame in reader:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ret, buffer = cv2.imencode(".jpg", frame_bgr)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
@app.route("/video_feed_orig/<filename>")
def video_feed_orig(filename):
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    return Response(gen_orig(filepath), mimetype='multipart/x-mixed-replace; boundary=frame')


# Multi-threading stuff
def run_ai_pipeline(command_queue, shared_queue):
    print("Running AI background process")

    while True:
        command = command_queue.get()

        video_path = command['filepath']
        num_layers = command['layers']
        num_frames = command['frames']
        interval = command['interval']

        print(f"Processing {video_path} with {num_layers} layers, {num_frames} frames")

        reader = imageio.get_reader(video_path)
        target_fps = reader.get_meta_data()["fps"]
        print(f"Target FPS: {target_fps}")
        frames_loaded = 0

        # ==========================================
        # 1a. INITIALIZE THE MODEL ONCE AT STARTUP
        # ==========================================
        print("Loading PyTorch model into memory...")
        device = torch.device("cuda")
        model = DMODNet(num_iterations=num_layers, evaluation=True, return_all=False)

        weights = f"dmodnet_{num_layers}_{num_frames}_{interval}_new_data.pth"
        model.load_state_dict(torch.load(weights, map_location=device))
        model.to(device) 
        model.eval() 

        print("Model loaded successfully!")

        # ==========================================
        # 1b. INITIALIZE OTHER STUFF
        # ==========================================
        mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)
        fifo_tensor = torch.zeros((512 * 512, num_frames), dtype=torch.float32)
        # ==========================================

        start_time = time.time()

        try:
            for i, frame in enumerate(reader):
                if not command_queue.empty():
                    print("New command received. Aborting current video")
                    break

                cv2_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                gray_frame = cv2.cvtColor(cv2_frame, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(gray_frame, (512, 512), interpolation=cv2.INTER_NEAREST)
                tensor_img = torch.from_numpy(img).float() / 255.0
                
                fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
                fifo_tensor[:, -1] = tensor_img.view(-1)
                frames_loaded += 1

                if frames_loaded >= num_frames:
                    current_time = time.time()
                    expected_time = start_time + (i/target_fps)
                    detections = np.empty((0, 4))

                    if current_time > expected_time:
                        pass
                    else:
                        batch_tensor = fifo_tensor.unsqueeze(0).to(device)
                        with torch.no_grad():
                            prediction = model(batch_tensor)
                        mask = prediction.view(512, 512).cpu().numpy()
                        
                        # Image post processing
                        edited_image = np.clip(mask, a_min=0.0, a_max=1.0)
                        edited_image = (edited_image * 255).astype(np.uint8)

                        edited_image = binarizer(edited_image, 3)
                        edited_image = closer(edited_image, 2)

                        # Tracking
                        contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        detections = []

                        for contour in contours:
                            x, y, w, h = cv2.boundingRect(contour)
                            detections.append([x, y, x+w, y+h])

                    detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
                    track_bbs_ids = mot_tracker.update(detections)

                    # Interpolating
                    if len(detections) == 0 and len(mot_tracker.trackers) > 0:
                        interpolated_tracks = []
                        for trk in mot_tracker.trackers:
                            if trk.time_since_update <= mot_tracker.max_age and trk.hits >= mot_tracker.min_hits:
                                bbox = trk.get_state()[0]
                                interpolated_tracks.append([bbox[0], bbox[1], bbox[2], bbox[3], trk.id + 1])
                        track_bbs_ids = np.array(interpolated_tracks)

                    # Displaying
                    display_image = cv2.resize(cv2_frame, (512, 512), interpolation=cv2.INTER_AREA)

                    if len(track_bbs_ids) > 0:
                        track_bbs_ids = track_bbs_ids[track_bbs_ids[:, 4].argsort()]

                    for tracked_object in track_bbs_ids:
                        x1, y1, x2, y2 = map(int, tracked_object[:4])
                        cv2.rectangle(display_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

                    elapsed_time = current_time - start_time
                    fps = (i + 1) / elapsed_time if elapsed_time > 0 else target_fps
                    
                    status_text = "Skipped" if current_time > expected_time else "Predicted"
                    color = (0, 0, 255) if current_time > expected_time else (0, 255, 0)
                    
                    display_image = cv2.putText(display_image, f"Frame {i} [{status_text}]", (20, 20), cv2.FONT_HERSHEY_COMPLEX, 0.6, color, 1, cv2.LINE_AA)
                    display_image = cv2.putText(display_image, f"FPS: {fps:.2f}", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 200, 150), 1, cv2.LINE_AA)
                    
                    # Side-by-side comparison
                    cv2_frame = cv2.resize(cv2_frame, (512, 512), interpolation=cv2.INTER_NEAREST)
                    combined_frame = cv2.hconcat([cv2_frame, display_image])

                    if shared_queue.full():
                        try:
                            shared_queue.get_nowait()
                        except mp.queues.Empty:
                            pass

                    shared_queue.put(combined_frame)
        
        finally:
            reader.close()
            if os.path.exists(video_path):
                os.remove(video_path)


def generate_web_stream(shared_queue):
    while True:
        if not shared_queue.empty():
            frame = shared_queue.get()

            ret, buffer = cv2.imencode(".jpg", frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Generate DMOD video
def process_video(video_path, num_layers, num_frames):
    reader = imageio.get_reader(video_path)
    target_fps = reader.get_meta_data()["fps"]
    print(f"Target FPS: {target_fps}")
    frames_loaded = 0

    # ==========================================
    # 1a. INITIALIZE THE MODEL ONCE AT STARTUP
    # ==========================================
    print("Loading PyTorch model into memory...")
    device = torch.device("cuda")
    model = DMODNet(num_iterations=num_layers, evaluation=True, return_all=False)

    weights = f"dmodnet_{num_layers}_{num_frames}_new_data.pth"
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device) 
    model.eval() 

    print("Model loaded successfully!")

    # ==========================================
    # 1b. INITIALIZE OTHER STUFF
    # ==========================================
    mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)
    fifo_tensor = torch.zeros((512 * 512, num_frames), dtype=torch.float32)
    # ==========================================

    start_time = time.time()

    try:
        for i, frame in enumerate(reader):
            cv2_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray_frame = cv2.cvtColor(cv2_frame, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(gray_frame, (512, 512), interpolation=cv2.INTER_NEAREST)
            tensor_img = torch.from_numpy(img).float() / 255.0
            
            fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
            fifo_tensor[:, -1] = tensor_img.view(-1)
            frames_loaded += 1

            if frames_loaded >= num_frames:
                current_time = time.time()
                expected_time = start_time + (i/target_fps)
                detections = np.empty((0, 4))

                if current_time > expected_time:
                    pass
                else:
                    batch_tensor = fifo_tensor.unsqueeze(0).to(device)
                    with torch.no_grad():
                        prediction = model(batch_tensor)
                    mask = prediction.view(512, 512).cpu().numpy()
                    
                    # Image post processing
                    edited_image = np.clip(mask, a_min=0.0, a_max=1.0)
                    edited_image = (edited_image * 255).astype(np.uint8)

                    edited_image = binarizer(edited_image, 3)
                    edited_image = closer(edited_image, 2)

                # Tracking
                contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                detections = []

                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    detections.append([x, y, x+w, y+h])
                        
                        

                detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
                track_bbs_ids = mot_tracker.update(detections)

                # Interpolating
                if len(detections) == 0 and len(mot_tracker.trackers) > 0:
                    interpolated_tracks = []
                    for trk in mot_tracker.trackers:
                        if trk.time_since_update <= mot_tracker.max_age and trk.hits >= mot_tracker.min_hits:
                            bbox = trk.get_state()[0]
                            interpolated_tracks.append([bbox[0], bbox[1], bbox[2], bbox[3], trk.id + 1])
                    track_bbs_ids = np.array(interpolated_tracks)

                # Displaying
                display_image = cv2.resize(cv2_frame, (512, 512), interpolation=cv2.INTER_AREA)

                if len(track_bbs_ids) > 0:
                    track_bbs_ids = track_bbs_ids[track_bbs_ids[:, 4].argsort()]

                for tracked_object in track_bbs_ids:
                    x1, y1, x2, y2 = map(int, tracked_object[:4])
                    cv2.rectangle(display_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

                elapsed_time = current_time - start_time
                fps = (i + 1) / elapsed_time if elapsed_time > 0 else target_fps
                
                status_text = "Skipped" if current_time > expected_time else "Predicted"
                color = (0, 0, 255) if current_time > expected_time else (0, 255, 0)
                
                display_image = cv2.putText(display_image, f"Frame {i} [{status_text}]", (20, 20), cv2.FONT_HERSHEY_COMPLEX, 0.6, color, 1, cv2.LINE_AA)
                display_image = cv2.putText(display_image, f"FPS: {fps:.2f}", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 200, 150), 1, cv2.LINE_AA)
                
                # Side-by-side comparison
                cv2_frame = cv2.resize(cv2_frame, (512, 512), interpolation=cv2.INTER_NEAREST)
                combined_frame = cv2.hconcat([cv2_frame, display_image])

                # Buffer stuff
                ret, buffer = cv2.imencode(".jpg", combined_frame)
                if not ret:
                    continue

                frame_bytes = buffer.tobytes()

                yield (b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    finally:
        reader.close()
        if os.path.exists(video_path):
            os.remove(video_path)

@app.route("/video_feed/<filename>")
def video_feed(filename):
    layers = request.args.get("layers", "20")
    frames = request.args.get("frames", "11")
    interval = request.args.get("interval", "2")
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    command = {
        "filepath": filepath,
        "layers": int(layers),
        "frames": int(frames),
        "interval": int(interval)
    }

    command_queue = app.config["COMMAND_QUEUE"]
    while not command_queue.empty():
        try:
            command_queue.get_nowait()
        except Exception:
            pass

    command_queue.put(command)

    return Response(generate_web_stream(app.config["FRAME_QUEUE"]), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    mp.set_start_method("spawn", force=True)

    command_queue = mp.Queue()
    frame_queue = mp.Queue(maxsize=2)
    app.config["COMMAND_QUEUE"] = command_queue
    app.config["FRAME_QUEUE"] = frame_queue

    ai_process = mp.Process(target=run_ai_pipeline, args=(command_queue, frame_queue))
    ai_process.daemon = True
    ai_process.start()

    app.run(host='0.0.0.0', port=5000, use_reloader=False)

        # return Response(generate_web_stream(app.config["FRAME_QUEUE"]), mimetype='multipart/x-mixed-replace; boundary=frame')
