# app.py
import streamlit as st
import cv2
import tempfile
import os
from deepface import DeepFace
from mtcnn import MTCNN
from collections import Counter
import numpy as np

st.set_page_config(layout="wide")
st.title("🎓 Classroom Emotion Detection (Accurate Human Detection)")

uploaded = st.file_uploader("Upload classroom video (mp4 / avi / mov)", type=["mp4", "avi", "mov"])

# Sidebar settings
st.sidebar.header("Performance settings")
SAMPLE_EVERY_N_FRAMES = st.sidebar.number_input("Process every Nth frame", min_value=1, max_value=30, value=5)
MAX_FRAMES = st.sidebar.number_input("Max frames to analyze (0 = all)", min_value=0, max_value=3000, value=0)

if uploaded:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded.read())
    input_path = tfile.name

    st.video(input_path)

    if st.button("Start Analysis"):
        with st.spinner("Processing video..."):
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                st.error("Could not read video.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            out_path = out_file.name
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

            emotion_counter = Counter()
            display_frame = st.empty()
            detector = MTCNN()  # Accurate face detector

            frame_idx = 0
            processed_frames = 0
            frames_to_process = total_frames if MAX_FRAMES == 0 else min(MAX_FRAMES, total_frames)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                annotate = frame.copy()

                if frame_idx % SAMPLE_EVERY_N_FRAMES == 0:
                    # Detect faces
                    faces = detector.detect_faces(frame)

                    for face in faces:
                        x, y, w, h = face['box']
                        x, y = max(0, x), max(0, y)
                        face_img = frame[y:y+h, x:x+w]

                        try:
                            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                            result = DeepFace.analyze(face_rgb, actions=["emotion"], enforce_detection=True, silent=True)
                            dom = result['dominant_emotion']
                        except:
                            dom = "unknown"

                        emotion_counter[dom] += 1

                        # Draw rectangle + label
                        cv2.rectangle(annotate, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        cv2.putText(annotate, dom, (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                writer.write(annotate)
                display_frame.image(cv2.cvtColor(annotate, cv2.COLOR_BGR2RGB))
                processed_frames += 1
                frame_idx += 1

                if MAX_FRAMES != 0 and frame_idx >= MAX_FRAMES:
                    break

            cap.release()
            writer.release()

        # ---------------- Display Results ----------------
        st.success("🎉 Processing Complete!")

        st.subheader("Emotion Summary")
        if len(emotion_counter) == 0:
            st.warning("No faces detected. Try lowering frame sampling or using a clearer video.")
        else:
            st.table(sorted(emotion_counter.items(), key=lambda x: -x[1]))

        st.subheader("Processed Video")
        st.video(out_path)

        with open(out_path, "rb") as f:
            st.download_button("Download Output Video", f, file_name="output_emotions.mp4", mime="video/mp4")

        try:
            os.remove(input_path)
        except:
            pass
