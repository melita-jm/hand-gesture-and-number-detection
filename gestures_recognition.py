
import cv2
import mediapipe as mp
import time
from collections import deque, Counter

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Request HD camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

TIP_IDS = [4, 8, 12, 16, 20]

WINDOW_NAME = "Two Hand Number + Gesture Detection"

# Number of recent frames used for gesture smoothing
SMOOTHING_FRAMES = 5

# Maintain separate histories for both hands
gesture_history = {
    "Left": deque(maxlen=SMOOTHING_FRAMES),
    "Right": deque(maxlen=SMOOTHING_FRAMES)
}


def is_finger_folded(landmarks, tip, pip):
    return landmarks.landmark[tip].y > landmarks.landmark[pip].y


def is_finger_extended(landmarks, tip, pip):
    return landmarks.landmark[tip].y < landmarks.landmark[pip].y


# Calculate Euclidean distance
def distance(a, b):
    return ((a.x - b.x)**2 + (a.y - b.y)**2) ** 0.5


# Count extended fingers
def count_fingers(landmarks, hand_label):
    fingers = []

    # Thumb detection based on handedness
    if hand_label == "Right":
        if landmarks.landmark[4].x < landmarks.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if landmarks.landmark[4].x > landmarks.landmark[3].x:
            fingers.append(1)
        else:
            fingers.append(0)

    # Other four fingers
    for tip in TIP_IDS[1:]:
        if is_finger_extended(landmarks, tip, tip - 2):
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


# Detect named hand gestures
def detect_named_gesture(finger_status, landmarks):

    lm = landmarks.landmark

    # Calculate palm size
    palm_size = distance(lm[0], lm[9])

    # Gesture 1: OK Sign
    if (palm_size > 0
            and distance(lm[4], lm[8]) < 0.25 * palm_size
            and finger_status[2:] == [1, 1, 1]):
        return "OK Sign"

    # Check whether the other four fingers are curled
    others_curled = all(
        distance(lm[tip], lm[0]) <
        distance(lm[tip - 2], lm[0])
        for tip in TIP_IDS[1:]
    )

    # Gesture 2 and 3: Thumbs Up and Thumbs Down
    if others_curled and palm_size > 0:

        dx = lm[4].x - lm[2].x
        dy = lm[4].y - lm[2].y

        if abs(dy) > abs(dx) and abs(dy) > 0.35 * palm_size:

            # Thumbs Up
            if lm[4].y < lm[3].y < lm[2].y:
                return "Thumbs Up"

            # Thumbs Down
            elif lm[4].y > lm[3].y > lm[2].y:
                return "Thumbs Down"

    # Gesture 4: Fist
    if finger_status == [0, 0, 0, 0, 0]:
        return "Fist"

    # Gesture 5: Open Palm
    elif finger_status == [1, 1, 1, 1, 1]:
        return "Open Palm"

    # Gesture 6: Pointing Up
    elif finger_status == [0, 1, 0, 0, 0]:
        return "Pointing Up"

    # Gesture 7: Victory
    elif finger_status == [0, 1, 1, 0, 0]:
        return "Victory"

    # Gesture 8: Rock Sign
    elif finger_status == [0, 1, 0, 0, 1]:
        return "Rock Sign"

    # Gesture 9: Call Me
    elif finger_status == [1, 0, 0, 0, 1]:
        return "Call Me"

    else:
        return None


# Smooth gesture and finger count using majority voting
def smooth_gesture(hand_label, gesture, number):

    history = gesture_history[hand_label]

    # Store current gesture and finger count
    history.append((gesture, number))

    # Find the most frequently detected result
    stable_result = Counter(history).most_common(1)[0][0]

    return stable_result


# Check whether the camera is available
if not cap.isOpened():
    print("Error: Unable to open webcam.")
    cap.release()
    exit()


# Create a resizable OpenCV window
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

# Set initial window size
cv2.resizeWindow(WINDOW_NAME, 1280, 820)

# Initialize FPS variables
previous_time = None
fps = 0.0


try:
    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    ) as hands:

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                print("Error: Unable to capture frame.")
                break

            # Flip the frame horizontally
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Detect hand landmarks
            results = hands.process(rgb)

            # Initialize values for each frame
            left_count = "-"
            right_count = "-"

            left_gesture = "No Hand"
            right_gesture = "No Hand"

            total_fingers = 0
            hands_detected = 0

            # Track which hands are currently visible
            detected_hands = set()

            # Get original frame dimensions
            height, width, _ = frame.shape

            if results.multi_hand_landmarks:

                for landmarks, handedness in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):

                    hands_detected += 1

                    # Identify left or right hand
                    hand_label = handedness.classification[0].label

                    # Record the detected hand
                    detected_hands.add(hand_label)

                    # Draw hand landmarks
                    mp_drawing.draw_landmarks(
                        frame,
                        landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    # Count fingers
                    fingers = count_fingers(landmarks, hand_label)

                    # Recognize gesture
                    named = detect_named_gesture(fingers, landmarks)

                    gesture = named if named else "Unknown Gesture"

                    # Calculate individual finger count
                    number = sum(fingers)

                    # Correct count for special gestures
                    if gesture in ["Thumbs Up", "Thumbs Down"]:
                        number = 1

                    elif gesture == "OK Sign":
                        number = 3

                    # Apply gesture and finger count smoothing
                    gesture, number = smooth_gesture(
                        hand_label,
                        gesture,
                        number
                    )

                    # Calculate combined finger count
                    total_fingers += number

                    # Store left-hand information
                    if hand_label == "Left":
                        left_count = number
                        left_gesture = gesture

                    # Store right-hand information
                    elif hand_label == "Right":
                        right_count = number
                        right_gesture = gesture

                    # Get wrist landmark position
                    wrist = landmarks.landmark[0]

                    x = int(wrist.x * width)
                    y = int(wrist.y * height)

                    # Keep hand label inside the frame
                    x = max(5, min(x - 30, width - 130))
                    y = max(25, min(y + 30, height - 10))

                    # Display hand label near the wrist
                    cv2.putText(
                        frame,
                        f"{hand_label}: {number}",
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

            # Clear history when a hand disappears
            for hand_label in gesture_history:
                if hand_label not in detected_hands:
                    gesture_history[hand_label].clear()

            # Resize display while preserving aspect ratio
            display_width = 1280
            display_height = int(height * display_width / width)

            frame = cv2.resize(
                frame,
                (display_width, display_height)
            )

            # Add a separate information panel above the video
            panel_height = 100

            frame = cv2.copyMakeBorder(
                frame,
                panel_height,
                0,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(30, 30, 30)
            )

            # Calculate FPS
            current_time = time.perf_counter()

            if previous_time is not None:

                elapsed_time = current_time - previous_time

                if elapsed_time > 0:

                    current_fps = 1 / elapsed_time

                    # Smooth FPS using Exponential Moving Average
                    if fps == 0:
                        fps = current_fps
                    else:
                        fps = 0.9 * fps + 0.1 * current_fps

            previous_time = current_time

            # Set FPS display color based on performance
            if fps >= 20:
                fps_color = (0, 255, 0)       # Green
            elif fps >= 10:
                fps_color = (0, 255, 255)     # Yellow
            else:
                fps_color = (0, 0, 255)       # Red

            # -------------------------------------------
            # ALIGNED INFORMATION PANEL
            # -------------------------------------------

            # Define equally spaced column positions
            col1 = 25
            col2 = display_width // 3 + 25
            col3 = 2 * display_width // 3 + 25

            # Define row positions
            row1 = 35
            row2 = 78

            # Common font settings
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2

            # Display number of detected hands
            cv2.putText(
                frame,
                f"Hands Detected: {hands_detected}",
                (col1, row1),
                font,
                font_scale,
                (255, 255, 255),
                thickness
            )

            # Display total finger count
            cv2.putText(
                frame,
                f"Total Fingers: {total_fingers if hands_detected else '-'} / 10",
                (col2, row1),
                font,
                font_scale,
                (0, 255, 0),
                thickness
            )

            # Display FPS
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (col3, row1),
                font,
                font_scale,
                fps_color,
                thickness
            )

            # Display left-hand information
            cv2.putText(
                frame,
                f"Left: {left_count} | {left_gesture}",
                (col1, row2),
                font,
                font_scale,
                (255, 255, 0),
                thickness
            )

            # Display right-hand information
            cv2.putText(
                frame,
                f"Right: {right_count} | {right_gesture}",
                (col2, row2),
                font,
                font_scale,
                (0, 255, 255),
                thickness
            )

            # Add a separator line below the information panel
            cv2.line(
                frame,
                (0, panel_height - 1),
                (display_width, panel_height - 1),
                (100, 100, 100),
                2
            )

            # Display webcam window
            cv2.imshow(WINDOW_NAME, frame)

            # Press ESC to exit
            if cv2.waitKey(5) & 0xFF == 27:
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
