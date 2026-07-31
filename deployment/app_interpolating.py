import cv2
import imageio
import time
import torch 
import numpy as np
from flask import Flask, Response
from main import DMODNet
from components.sort import Sort
from components.binarizer import binarizer
from components.morpher import closer


app = Flask(__name__)
CAMERA_SOURCE = "dataset/train/Split_Inputs/005/final_output.mp4" 
NUM_LAYERS = 20
NUM_FRAMES = 11
WEIGHTS = "dmod_20_11_new_data.pth"

# ==========================================
# 1a. INITIALIZE THE MODEL ONCE AT STARTUP
# ==========================================
print("Loading PyTorch model into memory...")
device = torch.device("cuda")
model = DMODNet(num_iterations=NUM_LAYERS, evaluation=True, return_all=False)
model.load_state_dict(torch.load(WEIGHTS, map_location=device))
model.to(device) 
model.eval() 

print("Model loaded successfully!")

# ==========================================
# 1b. INITIALIZE OTHER STUFF
# ==========================================
mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)
fifo_tensor = torch.zeros((512 * 512, NUM_FRAMES), dtype=torch.float32)

# ==========================================

def process_video(model, fifo_tensor, mot_tracker):
    reader = imageio.get_reader(CAMERA_SOURCE)
    target_fps = reader.get_meta_data()["fps"]
    # target_fps = 20
    print(f"Target FPS: {target_fps}")
    frames_loaded = 0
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

            if frames_loaded >= NUM_FRAMES:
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
                _ = mot_tracker.update(detections)

                # Interpolating
                active_tracks = []
                for trk in mot_tracker.trackers:
                    if (trk.hits >= mot_tracker.min_hits or mot_tracker.frame_count <= mot_tracker.min_hits) and \
                        trk.time_since_update <= mot_tracker.max_age:
                        bbox = trk.get_state()[0]
                        active_tracks.append([bbox[0], bbox[1], bbox[2], bbox[3], trk.id + 1])

                track_bbs_ids = np.array(active_tracks) if len(active_tracks) > 0 else np.empty((0, 5))

                # Displaying
                display_image = cv2.resize(cv2_frame, (512, 512), interpolation=cv2.INTER_AREA)

                if len(track_bbs_ids) > 0:
                    track_bbs_ids = track_bbs_ids[track_bbs_ids[:, 4].argsort()]

                # Dynamic Colouring
                is_estimated = current_time > expected_time
                # box_color = (0, 255, 255) if is_estimated else (0, 0, 255)
                box_color = (0, 255, 255) 



                for tracked_object in track_bbs_ids:
                    x1, y1, x2, y2 = map(int, tracked_object[:4])
                    cv2.rectangle(display_image, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 1)

                elapsed_time = current_time - start_time
                fps = (i + 1) / elapsed_time if elapsed_time > 0 else target_fps
                
                status_text = "Skipped" if current_time > expected_time else "Predicted"
                color = (0, 0, 255) if current_time > expected_time else (0, 255, 0)
                
                display_image = cv2.putText(display_image, f"Frame {i} [{status_text}]", (20, 20), cv2.FONT_HERSHEY_COMPLEX, 0.6, color, 1, cv2.LINE_AA)
                display_image = cv2.putText(display_image, f"FPS: {fps:.2f}", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 200, 150), 1, cv2.LINE_AA)
                

                # Buffer stuff
                ret, buffer = cv2.imencode(".jpg", display_image)
                if not ret:
                    continue

                frame_bytes = buffer.tobytes()

                yield (b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    finally:
        reader.close()


@app.route('/')
def video_feed():
    return Response(process_video(model, fifo_tensor, mot_tracker), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)