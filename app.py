import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import tensorflow as tf
import numpy as np
import itertools
import copy

# Load the trained model
model = tf.keras.models.load_model('keypoint_classifier.keras')

# Setup MediaPipe Hand Landmarker
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
hand_landmarker = vision.HandLandmarker.create_from_options(options)

# Define hand connections (indices of landmarks to connect)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20)   # Pinky
]

# Manually define your labels here
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']

# Pre-processing function (exact same as in data collection script)
def draw_hand_landmarks(image, landmarks):
    """
    Draw hand landmarks on the image
    """
    h, w, _ = image.shape
    
    # Draw connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            x1, y1 = int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h)
            x2, y2 = int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h)
            cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Draw landmarks
    for landmark in landmarks:
        x, y = int(landmark.x * w), int(landmark.y * h)
        cv2.circle(image, (x, y), 4, (0, 0, 255), -1)
    
    return image

def pre_process_landmark(landmark_list):
    """
    Preprocess landmark list:
    1. Convert to relative coordinates (subtract wrist)
    2. Normalize between -1 and 1
    3. Flatten to 1D array
    """
    if len(landmark_list) != 21:
        return None
    
    # Convert to relative coordinates (subtract wrist [index 0])
    wrist_x, wrist_y = landmark_list[0]
    relative_landmarks = []
    for x, y in landmark_list:
        relative_x = x - wrist_x
        relative_y = y - wrist_y
        relative_landmarks.append([relative_x, relative_y])
    
    # Normalize coordinates
    max_value = 0
    for x, y in relative_landmarks:
        max_value = max(max_value, abs(x), abs(y))
    
    if max_value == 0:
        return None
    
    normalized_landmarks = []
    for x, y in relative_landmarks:
        normalized_x = x / max_value
        normalized_y = y / max_value
        normalized_landmarks.append(normalized_x)
        normalized_landmarks.append(normalized_y)
    
    return normalized_landmarks

def calc_landmark_list(image, landmarks):
    """
    Convert MediaPipe landmarks to pixel coordinates
    """
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_list = []
    
    for landmark in landmarks:
        x = int(landmark.x * image_width)
        y = int(landmark.y * image_height)
        landmark_list.append([x, y])
    
    return landmark_list

def main():
    # Initialize OpenCV video capture
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    
    while True:
        # Read frame from camera
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        
        # Flip the frame horizontally for a selfie-view display
        frame = cv2.flip(frame, 1)
        debug_image = copy.deepcopy(frame)
        
        # Convert the BGR image to RGB and create MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process the image with MediaPipe Hand Landmarker
        results = hand_landmarker.detect(mp_image)
        
        # Draw landmarks and make predictions if hands are detected
        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                # Draw hand skeleton
                draw_hand_landmarks(frame, hand_landmarks)
                
                # Calculate landmark list
                landmark_list = calc_landmark_list(frame, hand_landmarks)
                
                # Preprocess landmarks
                preprocessed_landmarks = pre_process_landmark(landmark_list)
                
                if preprocessed_landmarks:
                    # Make prediction
                    prediction = model.predict(np.array([preprocessed_landmarks]))
                    class_id = np.argmax(prediction[0])
                    confidence = prediction[0][class_id]
                    
                    # Get the predicted label
                    predicted_label = labels[class_id]
                    
                    # Display the results
                    cv2.putText(
                        frame,
                        f'{predicted_label} ({confidence:.2f})',
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (0, 255, 0),
                        3,
                        cv2.LINE_AA
                    )
        
        # Display the frame
        cv2.imshow('Sign Language Detector', frame)
        
        # Exit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
