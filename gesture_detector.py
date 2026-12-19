
import cv2
import mediapipe as mp
from collections import deque, Counter


class GestureDetector:

    def __init__(
        self,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
        smoothing_frames=5
    ):

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        # Initialize MediaPipe Hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Finger tip landmark IDs
        self.TIP_IDS = [4, 8, 12, 16, 20]

        # Maintain separate histories for both hands
        self.gesture_history = {
            "Left": deque(maxlen=smoothing_frames),
            "Right": deque(maxlen=smoothing_frames)
        }

    # Check whether a finger is folded
    def is_finger_folded(self, landmarks, tip, pip):
        return (
            landmarks.landmark[tip].y >
            landmarks.landmark[pip].y
        )

    # Check whether a finger is extended
    def is_finger_extended(self, landmarks, tip, pip):
        return (
            landmarks.landmark[tip].y <
            landmarks.landmark[pip].y
        )

    # Calculate Euclidean distance
    def distance(self, a, b):
        return ((a.x - b.x)**2 + (a.y - b.y)**2) ** 0.5

    # Count extended fingers
    def count_fingers(self, landmarks, hand_label):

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
        for tip in self.TIP_IDS[1:]:

            if self.is_finger_extended(
                landmarks, tip, tip - 2
            ):
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    # Detect named hand gestures
    def detect_named_gesture(self, finger_status, landmarks):

        lm = landmarks.landmark

        # Calculate palm size
        palm_size = self.distance(lm[0], lm[9])

        # Gesture 1: OK Sign
        if (
            palm_size > 0
            and self.distance(lm[4], lm[8]) < 0.25 * palm_size
            and finger_status[2:] == [1, 1, 1]
        ):
            return "OK Sign"

        # Check whether the other four fingers are curled
        others_curled = all(
            self.distance(lm[tip], lm[0]) <
            self.distance(lm[tip - 2], lm[0])
            for tip in self.TIP_IDS[1:]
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
            return "Unknown Gesture"

    # Smooth gesture and finger count
    def smooth_gesture(self, hand_label, gesture, number):

        history = self.gesture_history[hand_label]

        # Store current detection
        history.append((gesture, number))

        # Apply majority voting
        stable_result = Counter(history).most_common(1)[0][0]

        return stable_result

    # Process a video frame
    def process_frame(self, frame, draw=True):

        # Flip frame horizontally
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect hand landmarks
        results = self.hands.process(rgb)

        # Initialize detection information
        detection_data = {
            "hands_detected": 0,
            "total_fingers": 0,
            "left_count": "-",
            "right_count": "-",
            "left_gesture": "No Hand",
            "right_gesture": "No Hand"
        }

        detected_hands = set()

        height, width, _ = frame.shape

        if results.multi_hand_landmarks:

            for landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):

                detection_data["hands_detected"] += 1

                # Identify left or right hand
                hand_label = handedness.classification[0].label

                detected_hands.add(hand_label)

                # Draw hand landmarks
                if draw:

                    self.mp_drawing.draw_landmarks(
                        frame,
                        landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

                # Count extended fingers
                fingers = self.count_fingers(
                    landmarks, hand_label
                )

                # Recognize gesture
                gesture = self.detect_named_gesture(
                    fingers, landmarks
                )

                # Calculate finger count
                number = sum(fingers)

                # Correct count for special gestures
                if gesture in ["Thumbs Up", "Thumbs Down"]:
                    number = 1

                elif gesture == "OK Sign":
                    number = 3

                # Apply gesture smoothing
                gesture, number = self.smooth_gesture(
                    hand_label,
                    gesture,
                    number
                )

                # Calculate total finger count
                detection_data["total_fingers"] += number

                # Store left-hand information
                if hand_label == "Left":

                    detection_data["left_count"] = number
                    detection_data["left_gesture"] = gesture

                # Store right-hand information
                elif hand_label == "Right":

                    detection_data["right_count"] = number
                    detection_data["right_gesture"] = gesture

                # Draw hand label near the wrist
                if draw:

                    wrist = landmarks.landmark[0]

                    x = int(wrist.x * width)
                    y = int(wrist.y * height)

                    # Keep label inside the frame
                    x = max(5, min(x - 30, width - 130))
                    y = max(25, min(y + 30, height - 10))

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
        for hand_label in self.gesture_history:

            if hand_label not in detected_hands:
                self.gesture_history[hand_label].clear()

        # Return processed frame and detection information
        return frame, detection_data

    # Reset gesture histories
    def reset_history(self):

        for history in self.gesture_history.values():
            history.clear()

    # Release MediaPipe resources
    def close(self):

        self.hands.close()
