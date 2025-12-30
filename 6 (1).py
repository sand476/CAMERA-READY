import cv2
import mediapipe as mp
import numpy as np
import os
import sys
import time
from keras.models import load_model

# Initialize MediaPipe Hands and OpenCV
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.8)
mp_drawing = mp.solutions.drawing_utils

# OpenCV video capture
cap = cv2.VideoCapture(0)

# Zoom factor and limits
zoom_factor = 1.0
zoom_step = 0.05
zoom_min = 1.0
zoom_max = 2.5

# Image save counter
image_counter = 0
output_dir = "captured_images"
os.makedirs(output_dir, exist_ok=True)

# Load the trained model
model = load_model(r'C:\Users\prachi\Desktop\MU_Codes\Sem5\gesture_model.h5')

# Preprocessing function to match model input
def preprocess_frame(frame):
    # Resize the frame to match input size expected by the model
    frame_resized = cv2.resize(frame, (320, 120))
    
    # Convert the frame to grayscale to match the model's expected input
    frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
    
    # Normalize pixel values to [0, 1]
    frame_normalized = frame_gray / 255.0
    
    # Add batch dimension (1, height, width, channels)
    frame_expanded = np.expand_dims(frame_normalized, axis=0)  # Add batch dimension
    frame_expanded = np.expand_dims(frame_expanded, axis=-1)  # Add channel dimension for grayscale (1 channel)
    
    return frame_expanded
def count_extended_fingers(hand_landmarks, width, height):
    """Count the number of extended fingers."""
    extended_fingers = 0

    # Finger landmarks (4, 8, 12, 16, 20 correspond to fingertips)
    finger_tips = [
        mp_hands.HandLandmark.THUMB_TIP,
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP,
    ]
    finger_dips = [
        mp_hands.HandLandmark.THUMB_IP,
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.PINKY_PIP,
    ]

    extended_states = []
    for tip, dip in zip(finger_tips, finger_dips):
        tip_coord = hand_landmarks.landmark[tip]
        dip_coord = hand_landmarks.landmark[dip]

        # Convert to pixel coordinates
        tip_y = tip_coord.y * height
        dip_y = dip_coord.y * height

        # Thumb uses x-coordinate for extension
        if tip == mp_hands.HandLandmark.THUMB_TIP:
            tip_x = tip_coord.x * width
            dip_x = dip_coord.x * width
            extended_states.append(tip_x < dip_x)  # Thumb extended
        else:
            extended_states.append(tip_y < dip_y)  # Other fingers extended

    return extended_states

# Gesture recognition loop
last_zoomin_time = 0
last_zoomout_time = 0
last_capture_time = 0  
countdown_time = 5

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for a mirrored view
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert the frame to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # Draw detected landmarks and process gestures
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Crop hand region and preprocess for model input
            hand_region = frame  # You can crop the hand region based on landmarks if needed
            processed_frame = preprocess_frame(hand_region)

            extended_states = count_extended_fingers(hand_landmarks, w, h)
            thumb_extended = extended_states[0]
            pointer_extended = extended_states[1]
            middle_extended = extended_states[2]
            ring_finger = extended_states[3]
            other_fingers_extended = any(extended_states[1:])

            wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            # Predict the gesture using the trained model
            prediction = model.predict(processed_frame)
            predicted_class = np.argmax(prediction, axis=1)[0]  # Get the predicted class

            # Display the predicted class on the frame
            cv2.putText(frame, f"Gesture: {predicted_class}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if predicted_class == 8:  # Example: Gesture for capture
                current_zoom_time = time.time()
                cv2.putText(frame, "Zoom Out", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                zoom_factor = max(zoom_factor - zoom_step, zoom_min)

           
            if thumb_extended and not other_fingers_extended:
                if thumb_tip.y < wrist.y and thumb_tip.y < index_tip.y: #Thumbs up
                    current_click_time = time.time()
                    if current_click_time - last_capture_time > 5:
                        cv2.putText(frame, "Thumbs Up: Click!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        image_path = os.path.join(output_dir, f"image_{image_counter}.jpg")
                        cv2.imwrite(image_path, frame)
                        print(f"Image saved to {image_path}")
                        image_counter += 1
                        last_capture_time = current_click_time
                        
                elif thumb_tip.y > wrist.y:  # Thumbs down gesture
                    cv2.putText(frame, "Thumbs Down: Exiting...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    print("Thumbs Down detected. Exiting application...")
                    cap.release()
                    cv2.destroyAllWindows()
                    sys.exit()

            elif thumb_extended and other_fingers_extended:
                current_zoom_time = time.time()
                cv2.putText(frame, "Zoom Out", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                zoom_factor = max(zoom_factor - zoom_step, zoom_min)
                

            elif not thumb_extended and pointer_extended and not any(extended_states[2:]):
                current_zoomout_time= time.time()
                cv2.putText(frame, "Zoom In", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                zoom_factor = min(zoom_factor + zoom_step, zoom_max)

    # Apply zoom effect
    if zoom_factor > 1.0:
        center_x, center_y = w // 2, h // 2
        new_w, new_h = int(w / zoom_factor), int(h / zoom_factor)
        x1, y1 = center_x - new_w // 2, center_y - new_h // 2
        x2, y2 = center_x + new_w // 2, center_y + new_h // 2

        # Ensure coordinates are within bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        zoomed_frame = frame[y1:y2, x1:x2]
        frame = cv2.resize(zoomed_frame, (w, h))

    # Display the frame
    cv2.imshow("Gesture-Controlled Camera", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()