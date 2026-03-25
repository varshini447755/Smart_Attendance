import cv2
import os
from deepface import DeepFace
import pandas as pd
from datetime import datetime

# --- CONFIG ---
DB_PATH = "./db"
LOG_FILE = "attendance_report.csv"

# 1. Setup Video Capture (0 is usually the default webcam)
video_capture = cv2.VideoCapture(0)

print("🚀 Starting Live Attendance... Press 'q' to quit.")

while True:
    # Capture frame-by-frame
    ret, frame = video_capture.read()
    if not ret:
        break

    # Display the live feed
    cv2.imshow('Twite AI - Attendance System', frame)

    # PRESS 's' TO SCAN/MARK ATTENDANCE
    if cv2.waitKey(1) & 0xFF == ord('s'):
        print("📸 Scanning face...")
        
        # Save the current frame temporarily to scan it
        temp_img = "temp_scan.jpg"
        cv2.imwrite(temp_img, frame)

        try:
            # Match the temporary image against the 'db' folder
            results = DeepFace.find(img_path=temp_img, 
                                    db_path=DB_PATH, 
                                    model_name='VGG-Face', 
                                    enforce_detection=False)

            if len(results) > 0 and not results[0].empty:
                matched_path = results[0].iloc[0]['identity']
                user_name = os.path.basename(matched_path).split('.')[0]
                
                # Log to CSV
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                new_entry = pd.DataFrame([[user_name, now, "Present"]], columns=["Name", "Timestamp", "Status"])
                new_entry.to_csv(LOG_FILE, mode='a', header=not os.path.exists(LOG_FILE), index=False)
                
                print(f"✅ Success! Marked: {user_name}")
            else:
                print("❌ Unknown Face")
        
        except Exception as e:
            print(f"⚠️ Scan Error: {e}")

    # PRESS 'q' TO QUIT
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
video_capture.release()
cv2.destroyAllWindows()
if os.path.exists("temp_scan.jpg"): os.remove("temp_scan.jpg")