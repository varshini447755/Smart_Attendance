import streamlit as st
import cv2
import os
import pandas as pd
from deepface import DeepFace
from datetime import datetime
from PIL import Image
import numpy as np

# --- PAGE CONFIG ---
st.set_page_config(page_title="Twite AI - Attendance System", layout="wide")
st.title("🤖 Smart Attendance System")

DB_PATH = "./db"
LOG_FILE = "attendance_report.csv"

# Ensure directories exist
if not os.path.exists(DB_PATH):
    os.makedirs(DB_PATH)

# --- SIDEBAR: ENROLLMENT ---
st.sidebar.header("👤 New User Enrollment")
new_name = st.sidebar.text_input("Enter Name")
uploaded_file = st.sidebar.file_uploader("Upload Face Image", type=['jpg', 'png', 'jpeg'])

if st.sidebar.button("Enroll User"):
    if new_name and uploaded_file:
        file_path = os.path.join(DB_PATH, f"{new_name}.jpg")
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.sidebar.success(f"Enrolled {new_name} successfully!")
    else:
        st.sidebar.error("Please provide both a name and an image.")

# --- MAIN PAGE: ATTENDANCE ---
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📸 Mark Attendance")
    img_file = st.camera_input("Take a photo to check-in")

    if img_file:
        # Convert streamlit file to OpenCV format
        img = Image.open(img_file)
        img_array = np.array(img)
        temp_path = "temp_capture.jpg"
        cv2.imwrite(temp_path, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))

        with st.spinner("Analyzing face..."):
            try:
                results = DeepFace.find(img_path=temp_path, db_path=DB_PATH, 
                                        model_name='VGG-Face', enforce_detection=False)
                
                if len(results) > 0 and not results[0].empty:
                    matched_path = results[0].iloc[0]['identity']
                    user_name = os.path.basename(matched_path).split('.')[0]
                    
                    # Log Attendance
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    new_entry = pd.DataFrame([[user_name, now, "Present"]], columns=["Name", "Timestamp", "Status"])
                    new_entry.to_csv(LOG_FILE, mode='a', header=not os.path.exists(LOG_FILE), index=False)
                    
                    st.success(f"✅ Verified: {user_name}! Attendance marked at {now}")
                    st.balloons()
                else:
                    st.error("❌ Face not recognized. Please enroll first.")
            except Exception as e:
                st.error(f"Error: {e}")

with col2:
    st.header("📋 Live Report")
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        st.dataframe(df.tail(10), use_container_width=True)
    else:
        st.info("No records yet.")

# Clean up
if os.path.exists("temp_capture.jpg"): os.remove("temp_capture.jpg")
