import streamlit as st

st.set_page_config(page_title="Emotion Detection Test App", layout="centered")

st.title("🎥 Emotion Detection Test App")

st.write("✅ Streamlit is working correctly!")

# Video upload
video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if video is not None:
    st.success("Video uploaded successfully!")
    
    st.subheader("📽 Uploaded Video Preview:")
    st.video(video)
