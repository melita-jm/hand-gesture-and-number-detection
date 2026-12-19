
import cv2
import time


# Class for FPS monitoring
class FPSCounter:

    def __init__(self):

        self.previous_time = None
        self.fps = 0.0

    # Calculate and smooth FPS
    def update(self):

        current_time = time.perf_counter()

        if self.previous_time is not None:

            elapsed_time = current_time - self.previous_time

            if elapsed_time > 0:

                current_fps = 1 / elapsed_time

                # Exponential Moving Average
                if self.fps == 0:
                    self.fps = current_fps
                else:
                    self.fps = (
                        0.9 * self.fps + 0.1 * current_fps
                    )

        self.previous_time = current_time

        return self.fps

    # Return FPS color based on performance
    def get_color(self):

        if self.fps >= 20:
            return (0, 255, 0)       # Green

        elif self.fps >= 10:
            return (0, 255, 255)     # Yellow

        else:
            return (0, 0, 255)       # Red

    # Reset FPS values
    def reset(self):

        self.previous_time = None
        self.fps = 0.0


# Resize frame while preserving aspect ratio
def resize_frame(frame, display_width=1280):

    height, width = frame.shape[:2]

    display_height = int(
        height * display_width / width
    )

    return cv2.resize(
        frame,
        (display_width, display_height)
    )


# Create the aligned information panel
def draw_information_panel(
    frame,
    data,
    fps,
    fps_color,
    display_width=1280
):

    # Resize the webcam frame
    frame = resize_frame(frame, display_width)

    # Information panel height
    panel_height = 100

    # Add a separate panel above the webcam feed
    frame = cv2.copyMakeBorder(
        frame,
        panel_height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30)
    )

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

    # Extract detection information
    hands_detected = data["hands_detected"]

    total_fingers = (
        data["total_fingers"]
        if hands_detected else "-"
    )

    left_count = data["left_count"]
    right_count = data["right_count"]

    left_gesture = data["left_gesture"]
    right_gesture = data["right_gesture"]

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
        f"Total Fingers: {total_fingers} / 10",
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

    # Add separator line below the panel
    cv2.line(
        frame,
        (0, panel_height - 1),
        (display_width, panel_height - 1),
        (100, 100, 100),
        2
    )

    # Return the final display frame
    return frame
