import cv2
import mediapipe as mp
import time
from datetime import datetime
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.7, min_tracking_confidence=0.7)
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Load EfficientDet model from TensorFlow Hub
model_url = "https://tfhub.dev/tensorflow/efficientdet/lite2/detection/1"
detector = hub.load(model_url)

def detect_objects(image):
    input_tensor = tf.convert_to_tensor(image, dtype=tf.uint8)[tf.newaxis, ...]
    detections = detector(input_tensor)  # EfficientDet returns a tuple
    return detections

def draw_boxes(image, detections, threshold=0.5):
    detection_boxes = detections[0]['detection_boxes'][0].numpy()
    detection_classes = detections[0]['detection_classes'][0].numpy().astype(int)
    detection_scores = detections[0]['detection_scores'][0].numpy()

    height, width, _ = image.shape
    for i in range(len(detection_scores)):
        score = detection_scores[i]
        if score > threshold:
            y_min, x_min, y_max, x_max = detection_boxes[i]
            (x1, y1, x2, y2) = (int(x_min * width), int(y_min * height),
                                int(x_max * width), int(y_max * height))
            label = detection_classes[i]
            
            # Assuming class IDs 1 and 2 represent "knife" and "gun"
            if label in [1, 2]:  
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(image, f"Threat {label} ({score:.2f})", 
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                            (0, 0, 255), 2)

def calculate_face_coverage(face_landmarks, brightness):
    critical_landmarks = [33, 133, 362, 263, 1, 2, 98, 324, 13, 14] 
    total_landmarks = len(critical_landmarks)
    visible_landmarks = 0

    visibility_threshold = 0.6 - (brightness / 255.0) * 0.2
    z_threshold_min = -0.1 - (brightness / 255.0) * 0.05
    z_threshold_max = 0.1 + (brightness / 255.0) * 0.05

    for idx in critical_landmarks:
        landmark = face_landmarks[idx]
        if landmark.visibility > visibility_threshold and z_threshold_min < landmark.z < z_threshold_max:  
            visible_landmarks += 1

    coverage = (visible_landmarks / total_landmarks) * 100
    return coverage

def analyze_behavior(pose_landmarks):
    left_hand_y = pose_landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y
    right_hand_y = pose_landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y
    nose_y = pose_landmarks[mp_pose.PoseLandmark.NOSE].y

    if left_hand_y < nose_y or right_hand_y < nose_y:
        return True  
    return False

cap = cv2.VideoCapture("sample2.mp4")  
alert_message = "Warning: Potential Threat!"
alert_duration = 3
last_alert_time = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray_frame)

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_results = face_mesh.process(image_rgb)
    pose_results = pose.process(image_rgb)

    unusual_behavior_detected = False

    if face_results.multi_face_landmarks:
        for face_landmarks in face_results.multi_face_landmarks:
            coverage = calculate_face_coverage(face_landmarks.landmark, brightness)
            print(f"Coverage: {coverage:.2f}% (Brightness: {brightness:.2f})")

            if coverage < 20:  
                current_time = time.time()
                if current_time - last_alert_time > alert_duration:
                    cv2.putText(frame, alert_message, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    filename = f"warning_image_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    last_alert_time = current_time

    if pose_results.pose_landmarks:
        unusual_behavior_detected = analyze_behavior(pose_results.pose_landmarks.landmark)

    if unusual_behavior_detected:
        cv2.putText(frame, "Unusual Behavior Detected!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"behavior_warning_{timestamp}.jpg"
        cv2.imwrite(filename, frame)

    detections = detect_objects(image_rgb)
    draw_boxes(frame, detections)

    cv2.imshow('Surveillance System', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
