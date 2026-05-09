import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import time


DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    '..',
    'data',
    'landmarks'
)

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    '..',
    'models',
    'pose_landmarker_lite.task'
)

ACTIONS = ['left', 'right', 'accelerate', 'brake', 'neutral']

SEQUENCE_LENGTH = 15        # 0.5 seconds
SAMPLES_PER_ACTION = 100

IMPORTANT_LANDMARKS = [11, 12, 13, 14, 15, 16]

UPPER_BODY_CONNECTIONS = [
    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16),

    (11, 12)
]


def setup_folders():

    for action in ACTIONS:
        path = os.path.join(DATA_DIR, action)
        os.makedirs(path, exist_ok=True)

# =========================
# NORMALIZED KEYPOINTS
# =========================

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

# =========================
# DRAW SKELETON
# =========================

def draw_upper_body(frame, pose_result):

    if not pose_result.pose_landmarks:
        return

    pose = pose_result.pose_landmarks[0]

    h, w, _ = frame.shape

    points = {}

    for idx in IMPORTANT_LANDMARKS:

        lm = pose[idx]

        x = int(lm.x * w)
        y = int(lm.y * h)

        points[idx] = (x, y)

        cv2.circle(frame, (x, y), 6, (0,255,0), -1)

    for start, end in UPPER_BODY_CONNECTIONS:

        if start in points and end in points:

            cv2.line(
                frame,
                points[start],
                points[end],
                (255,255,255),
                3
            )

# =========================
# COUNTDOWN
# =========================

def countdown(cap, action):

    for i in range(2, 0, -1):

        ret, frame = cap.read()

        if not ret:
            return False

        cv2.putText(
            frame,
            f"{action.upper()} in {i}",
            (150, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0,255,0),
            4
        )

        cv2.imshow("Collection", frame)

        cv2.waitKey(1000)

    return True

# =========================
# MAIN COLLECTION
# =========================

def collect_data():

    setup_folders()

    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    detector = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)

    timestamp = 0

    for action in ACTIONS:

        action_path = os.path.join(DATA_DIR, action)

        existing_files = [
            f for f in os.listdir(action_path)
            if f.endswith(".npy")
        ]

        if existing_files:

            existing_indices = [
                int(f.split('_')[-1].split('.')[0])
                for f in existing_files
            ]

            start_sequence = max(existing_indices) + 1

        else:
            start_sequence = 0

        print(f"\nCollecting '{action}'")
        print(f"Starting at sequence {start_sequence}")

        for sequence in range(start_sequence, SAMPLES_PER_ACTION):

            if not countdown(cap, action):
                break

            sequence_data = []

            for frame_num in range(SEQUENCE_LENGTH):

                ret, frame = cap.read()

                if not ret:
                    break

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                results = detector.detect_for_video(
                    mp_image,
                    timestamp
                )

                timestamp += 33

                draw_upper_body(frame, results)

                cv2.putText(
                    frame,
                    f"{action} | Sample {sequence} | Frame {frame_num}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,0,255),
                    2
                )

                cv2.imshow("Collection", frame)

                keypoints = extract_keypoints(results)

                sequence_data.append(keypoints)

                if cv2.waitKey(1) & 0xFF == ord('q'):

                    cap.release()
                    cv2.destroyAllWindows()
                    detector.close()

                    return

            if len(sequence_data) == SEQUENCE_LENGTH:

                save_path = os.path.join(
                    action_path,
                    f"{action}_{sequence:03d}.npy"
                )

                np.save(
                    save_path,
                    np.array(sequence_data)
                )

                print(f"Saved: {save_path}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

# =========================

if __name__ == "__main__":
    collect_data()