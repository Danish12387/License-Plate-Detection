import streamlit as st
from ultralytics import YOLO
import cv2
from PIL import Image
import numpy as np
import tempfile
import os
import subprocess

MODEL_PATH = "License_Detector.pt"


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


model = load_model()

st.title("🚗 License Plate Detection (YOLO11)")
st.write("Upload an image or video. The model will detect license plates in real-time.")

uploaded_file = st.file_uploader(
    "Upload an image or video",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi"]
)

if uploaded_file is not None:
    file_type = uploaded_file.type

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    if "video" in file_type or uploaded_file.name.endswith((".mp4", ".avi", ".mov")):
        st.video(tmp_path)
        st.write("Video uploaded. Click 'Predict Video' to start detection.")

        if st.button("Predict Video"):
            st.write(
                "Processing video... This may take a while depending on length.")

            cap = cv2.VideoCapture(tmp_path)
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0 or fps is None:
                fps = 30

            out_path = tmp_path.replace(
                os.path.splitext(tmp_path)[1], "_output.mp4")
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(
                *'mp4v'), fps, (frame_width, frame_height))

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            progress_bar = st.progress(0)

            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                results = model.predict(frame, conf=0.25, save=False)
                result = results[0]

                annotated_frame = frame
                if result.boxes is not None and len(result.boxes) > 0:
                    annotated_frame = result.plot()

                # out.write(cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))
                out.write(annotated_frame)
                frame_count += 1
                if total_frames > 0:
                    progress_bar.progress(min(frame_count / total_frames, 1.0))

            cap.release()
            out.release()

            # Re-encode video to ensure RGB colors are correct
            rgb_out_path = tmp_path.replace(
                os.path.splitext(tmp_path)[1],
                "_output_rgb.mp4"
            )

            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i", out_path,
                        "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        "-an",
                        rgb_out_path
                    ],
                    check=True,
                    capture_output=True,
                    text=True
                )

                st.success("Video processing complete!")

                with open(rgb_out_path, "rb") as video_file:
                    video_bytes = video_file.read()

                st.download_button(
                    label="Download Processed Video",
                    data=video_bytes,
                    file_name="processed_video.mp4",
                    mime="video/mp4"
                )
            except subprocess.CalledProcessError as e:
                st.error("Video encoding failed.")
                st.code(e.stderr[-2000:]
                        if e.stderr else "No FFmpeg error details.")

            st.success("Video processing complete!")
            st.download_button(
                label="Download Processed Video",
                data=open(rgb_out_path, "rb").read(),
                file_name="processed_video.mp4",
                mime="video/mp4"
            )

    else:
        image = Image.open(tmp_path).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Predict Image"):
            results = model.predict(
                source=np.array(image),
                conf=0.25,
                save=False
            )

            result = results[0]

            if result.boxes is None or len(result.boxes) == 0:
                st.warning("No license plates detected.")
            else:
                annotated_img = result.plot()
                st.image(annotated_img, caption="Prediction Result",
                         use_container_width=True)

                st.subheader("Detections:")
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0]) * 100
                    label = model.names[cls_id]
                    st.write(f"- **{label}** ({conf:.2f}%)")

            st.success("Image processing complete!")
