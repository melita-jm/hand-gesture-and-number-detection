
import cv2
import av
import streamlit as st
import threading

from streamlit_webrtc import webrtc_streamer, WebRtcMode
from gesture_detector import GestureDetector
from utils import FPSCounter


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Hand Gesture & Number Detection",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 1rem;
        max-width: 1250px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #80808050;
        padding: 12px 18px;
        border-radius: 12px;
        background-color: rgba(128, 128, 128, 0.04);
    }

    div[data-testid="stMetricValue"] {
        font-size: 30px;
    }

    div[data-testid="stVerticalBlock"] {
        gap: 0.7rem;
    }

    .subtitle {
        color: #888888;
        font-size: 15px;
        margin-bottom: 8px;
    }

    h1 {
        font-size: 2rem !important;
    }

    h2 {
        font-size: 1.4rem !important;
    }

    h3 {
        font-size: 1.15rem !important;
    }

    hr {
        margin-top: 0.6rem;
        margin-bottom: 0.6rem;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("✋ Hand Gesture & Number Detection System")

st.markdown(
    '<p class="subtitle">'
    'Real-time hand gesture recognition '
    'and finger counting using MediaPipe and OpenCV.'
    '</p>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Detection Settings")

    detection_confidence = st.slider(
        "Detection Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.7,
        step=0.1
    )

    tracking_confidence = st.slider(
        "Tracking Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1
    )

    smoothing_frames = st.slider(
        "Gesture Smoothing Frames",
        min_value=1,
        max_value=15,
        value=5
    )

    show_landmarks = st.checkbox(
        "Show Hand Landmarks",
        value=True
    )

    st.caption(
        "Stop and restart the camera after "
        "changing detection settings."
    )

    st.divider()

    st.header("Supported Gestures")

    gestures = [
        "Fist",
        "Open Palm",
        "Thumbs Up",
        "Thumbs Down",
        "OK Sign",
        "Pointing Up",
        "Victory",
        "Rock Sign",
        "Call Me"
    ]

    for gesture in gestures:
        st.write("•", gesture)

    st.divider()

    st.header("Technologies")

    st.write("Python")
    st.write("OpenCV")
    st.write("MediaPipe")
    st.write("Streamlit")
    st.write("WebRTC")


# --------------------------------------------------
# SHARED DETECTION DATA
# --------------------------------------------------

def empty_detection_data():

    return {
        "hands_detected": 0,
        "total_fingers": 0,
        "left_count": "-",
        "right_count": "-",
        "left_gesture": "No Hand",
        "right_gesture": "No Hand",
        "fps": 0.0
    }


if "detection_state" not in st.session_state:

    st.session_state.detection_state = {
        "lock": threading.Lock(),
        "data": empty_detection_data()
    }


shared_state = st.session_state.detection_state


# --------------------------------------------------
# VIDEO PROCESSOR
# --------------------------------------------------

class GestureVideoProcessor:

    def __init__(self):

        self.detector = GestureDetector(
            max_num_hands=2,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            smoothing_frames=smoothing_frames
        )

        self.fps_counter = FPSCounter()

        self.show_landmarks = show_landmarks

    def recv(self, frame):

        # Convert frame to OpenCV format
        image = frame.to_ndarray(format="bgr24")

        # Resize while preserving aspect ratio
        height, width = image.shape[:2]

        target_width = 640

        target_height = int(
            height * target_width / width
        )

        image = cv2.resize(
            image,
            (target_width, target_height)
        )

        # Detect hand gestures
        image, data = self.detector.process_frame(
            image,
            draw=self.show_landmarks
        )

        # Calculate FPS
        fps = self.fps_counter.update()

        # Update shared detection information
        with shared_state["lock"]:

            shared_state["data"] = {
                **data,
                "fps": fps
            }

        # Return only the processed camera frame
        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )

    def on_ended(self):

        self.detector.close()


# --------------------------------------------------
# DASHBOARD LAYOUT
# --------------------------------------------------

statistics_container = st.container()

st.divider()

camera_col, results_col = st.columns(
    [1.5, 1],
    gap="large"
)


# --------------------------------------------------
# CAMERA SECTION
# --------------------------------------------------

with camera_col:

    st.subheader("📷 Live Gesture Detection")

    webrtc_ctx = webrtc_streamer(
        key="hand-gesture-detection",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=GestureVideoProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 30}
            },
            "audio": False
        },
        async_processing=False
    )

    st.caption(
        "Click START to activate the webcam "
        "and STOP to release it."
    )


# --------------------------------------------------
# LIVE STATISTICS
# --------------------------------------------------

@st.fragment(run_every=0.5)
def display_statistics():

    if webrtc_ctx.state.playing:

        with shared_state["lock"]:
            data = shared_state["data"].copy()

    else:

        data = empty_detection_data()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Hands Detected",
        f'{data["hands_detected"]} / 2'
    )

    col2.metric(
        "Total Fingers",
        f'{data["total_fingers"]} / 10'
    )

    col3.metric(
        "Processing FPS",
        f'{data["fps"]:.1f}'
    )


with statistics_container:

    display_statistics()


# --------------------------------------------------
# HAND DETECTION RESULTS
# --------------------------------------------------

@st.fragment(run_every=0.5)
def display_hand_results():

    if webrtc_ctx.state.playing:

        with shared_state["lock"]:
            data = shared_state["data"].copy()

        st.success("● Camera Active")

    else:

        data = empty_detection_data()

        with shared_state["lock"]:
            shared_state["data"] = data.copy()

        st.info("● Camera Inactive")

    # Left-hand results
    with st.container(border=True):

        st.markdown("### ✋ Left Hand")

        gesture_col, count_col = st.columns([2, 1])

        gesture_col.metric(
            "Gesture",
            data["left_gesture"]
        )

        count_col.metric(
            "Fingers",
            data["left_count"]
        )

    # Right-hand results
    with st.container(border=True):

        st.markdown("### 🤚 Right Hand")

        gesture_col, count_col = st.columns([2, 1])

        gesture_col.metric(
            "Gesture",
            data["right_gesture"]
        )

        count_col.metric(
            "Fingers",
            data["right_count"]
        )


with results_col:

    st.subheader("📊 Detection Results")

    display_hand_results()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Hand Gesture & Number Detection System | "
    "Powered by MediaPipe, OpenCV and Streamlit"
)
