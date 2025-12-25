import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os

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

# Ask user for Class ID
target_id = int(input("Enter the Class ID (number) you want to collect data for: "))

# Setup OpenCV video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

def calc_landmark_list(landmarks, image_width, image_height):
    """
    Convert MediaPipe landmarks to pixel coordinates
    """
    landmark_list = []
    for landmark in landmarks:
        x = int(landmark.x * image_width)
        y = int(landmark.y * image_height)
        landmark_list.append([x, y])
    return landmark_list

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

def log_to_csv(label_id, landmarks):
    """
    Save label ID and 42 normalized values to keypoint.csv
    """
    # Check if file exists, if not create header
    file_exists = os.path.isfile('keypoint.csv')
    
    with open('keypoint.csv', 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        if not file_exists:
            # Create header (label + 42 coordinates)
            header = ['label'] + [f'x{i}' for i in range(21)] + [f'y{i}' for i in range(21)]
            writer.writerow(header)
        
        # Write data row
        row = [label_id] + landmarks
        writer.writerow(row)
    
    print(f"Data saved: Label {label_id} with {len(landmarks)} values")

print("Hand Gesture Data Collection")
print(f"Collecting data for Class ID: {target_id}")
print("Press 'k' to save landmark data")
print("Press 'q' to quit")

try:
    while True:
        # Read frame from camera
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break
        
        # Flip the frame horizontally for a selfie-view display
        frame = cv2.flip(frame, 1)
        
        # Convert the BGR image to RGB and create MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process the image with MediaPipe Hand Landmarker
        results = hand_landmarker.detect(mp_image)
        
        # Draw landmarks if hands are detected
        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                draw_hand_landmarks(frame, hand_landmarks)
        
        # Display the frame
        cv2.imshow('Hand Gesture Data Collection', frame)
        
        # Wait for key press
        key = cv2.waitKey(1) & 0xFF
        
        # Exit if 'q' is pressed
        if key == ord('q'):
            break
        
        # Save data if 'k' key is pressed
        if key == ord('k'):
            if results.hand_landmarks:
                hand_landmarks_list = results.hand_landmarks[0]
                h, w, _ = frame.shape
                
                # Convert landmark list to pixel coordinates
                landmark_list = []
                for landmark in hand_landmarks_list:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    landmark_list.append([x, y])
                
                # Preprocess landmarks
                normalized_landmarks = pre_process_landmark(landmark_list)
                
                if normalized_landmarks:
                    log_to_csv(target_id, normalized_landmarks)
                    print(f"Saved frame for ID {target_id}")
            else:
                print("No hand detected. Please position your hand in front of the camera.")

except KeyboardInterrupt:
    pass
finally:
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Data collection stopped.")