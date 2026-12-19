
import cv2

from gesture_detector import GestureDetector
from utils import FPSCounter, draw_information_panel


WINDOW_NAME = "Two Hand Number + Gesture Detection"


def main():

    # Initialize webcam
    cap = cv2.VideoCapture(0)

    # Request HD camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Check whether the camera is available
    if not cap.isOpened():
        print("Error: Unable to open webcam.")
        cap.release()
        return

    detector = None

    try:

        # Initialize gesture detector
        detector = GestureDetector(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            smoothing_frames=5
        )

        # Initialize FPS counter
        fps_counter = FPSCounter()

        # Create resizable OpenCV window
        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(WINDOW_NAME, 1280, 820)

        print("Hand Gesture Detection started.")
        print("Press ESC to exit.")

        # Main video processing loop
        while cap.isOpened():

            # Capture webcam frame
            ret, frame = cap.read()

            if not ret:
                print("Error: Unable to capture frame.")
                break

            # Process frame using gesture detector
            frame, data = detector.process_frame(frame)

            # Calculate FPS
            fps = fps_counter.update()

            # Get FPS display color
            fps_color = fps_counter.get_color()

            # Draw aligned information panel
            frame = draw_information_panel(
                frame,
                data,
                fps,
                fps_color
            )

            # Display final output
            cv2.imshow(WINDOW_NAME, frame)

            # Press ESC to exit
            if cv2.waitKey(5) & 0xFF == 27:
                break

    finally:

        # Release webcam resources
        cap.release()

        # Release MediaPipe resources
        if detector is not None:
            detector.close()

        # Close OpenCV windows
        cv2.destroyAllWindows()

        print("Hand Gesture Detection stopped.")


# Entry point of the application
if __name__ == "__main__":
    main()
