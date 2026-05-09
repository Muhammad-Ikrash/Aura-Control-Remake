import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import torch
import torch.nn.functional as F
import vgamepad as vg
import os
import sys

# Add parent directory to path to import models
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.lstm_model import ActionLSTM

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'pose_landmarker_lite.task')
ACTIONS = ['left', 'right', 'accelerate', 'brake', 'neutral']
SEQUENCE_LENGTH = 15
CONFIDENCE_THRESHOLD = 0.8

IMPORTANT_LANDMARKS = [11, 12, 13, 14, 15, 16]

UPPER_BODY_CONNECTIONS = [
    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16),

    (11, 12)
]

def extract_keypoints(pose_result):
    feature_vector = []
    if pose_result.pose_landmarks:
        pose = pose_result.pose_landmarks[0]
        left_shoulder = pose[11]
        right_shoulder = pose[12]

        center_x = (left_shoulder.x + right_shoulder.x) / 2
        center_y = (left_shoulder.y + right_shoulder.y) / 2
        center_z = (left_shoulder.z + right_shoulder.z) / 2

        for idx in IMPORTANT_LANDMARKS:
            lm = pose[idx]
            feature_vector.extend([
                lm.x - center_x,
                lm.y - center_y,
                lm.z - center_z
            ])
    else:
        feature_vector = np.zeros(len(IMPORTANT_LANDMARKS) * 3)

    return np.array(feature_vector)

def draw_upper_body(frame, pose_result):
    if not pose_result.pose_landmarks:
        return
    pose = pose_result.pose_landmarks[0]
    h, w, _ = frame.shape
    points = {}
    for idx in IMPORTANT_LANDMARKS:
        lm = pose[idx]
        px, py = int(lm.x * w), int(lm.y * h)
        points[idx] = (px, py)
        cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

    for connection in UPPER_BODY_CONNECTIONS:
        start_idx, end_idx = connection
        if start_idx in points and end_idx in points:
            cv2.line(frame, points[start_idx], points[end_idx], (255, 255, 255), 2)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_size = 18  # 6 important landmarks * 3 coordinates
    model = ActionLSTM(input_size, 64, 2, len(ACTIONS)).to(device)
    
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'trained', 'best_model.pth')
    if not os.path.exists(model_path):
        print("Pre-trained model not found. Please train the model first.")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    gamepad = vg.VX360Gamepad()
    
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    detector = vision.PoseLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    sequence = []
    current_action = "neutral"
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
            
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        results = detector.detect(mp_image)
        
        draw_upper_body(frame, results)
        
        sequence.append(extract_keypoints(results))
        sequence = sequence[-SEQUENCE_LENGTH:]
        
        if len(sequence) == SEQUENCE_LENGTH:
            with torch.no_grad():
                input_seq = torch.FloatTensor([sequence]).to(device)
                outputs = model(input_seq)
                probs = F.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probs, 1)
                
                if confidence.item() > CONFIDENCE_THRESHOLD:
                    current_action = ACTIONS[predicted_idx.item()]
                else:
                    current_action = "neutral"
                    
            gamepad.reset()
            if current_action == 'left': gamepad.left_joystick_float(x_value_float=-1.0, y_value_float=0.0)
            elif current_action == 'right': gamepad.left_joystick_float(x_value_float=1.0, y_value_float=0.0)
            elif current_action == 'accelerate': gamepad.right_trigger_float(value_float=1.0)
            elif current_action == 'brake': gamepad.left_trigger_float(value_float=1.0)
            gamepad.update()
            
        cv2.putText(frame, f'Action: {current_action}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow('Real-time Gesture Control', frame)
        
        if cv2.waitKey(10) & 0xFF == ord('q'): break
            
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

if __name__ == '__main__':
    main()
