🚀 Approach
The system follows a modular Computer Vision Pipeline divided into four distinct phases:

Face Enrollment (Database Creation): The system uses a directory-based enrollment. Any image placed in the ./db folder is automatically processed. The name of the file is used as the person's identity.

Feature Extraction (The AI Core): Instead of simple pixel comparison, the system utilizes the VGG-Face model to extract 128-dimensional mathematical "embeddings" for every face. This allows the system to recognize a person even if the lighting or their expression changes.

Real-Time Matching: Using a webcam feed via OpenCV, the system captures frames and compares live face embeddings against the stored database using Cosine Similarity.

Data Persistence: Once a match is confirmed, the system verifies the identity and appends a timestamped record into a local CSV file, ensuring the data is saved and retrievable.

🛠️ Tools & Technologies Used
Programming Language: Python 3.10+

Computer Vision: OpenCV (for video stream processing and image manipulation).

Deep Learning Framework: DeepFace (utilizing a TensorFlow backend for facial recognition).

Neural Network Model: VGG-Face (chosen for its balance between processing speed and accuracy).

Data Management: Pandas (for structured logging and report generation).

Development Environment: VS Code.

⚠️ Challenges Faced & Solutions
Handling Environmental Lighting: Initially, variations in room lighting led to "Unknown Face" errors.

Solution: Implemented preprocessing/normalization within the pipeline and utilized a model robust to light variance.

Processing Latency: Running AI scans on every single frame caused the video to lag.

Solution: Optimized the system to only trigger a face scan upon a specific user input (pressing the 's' key), keeping the live feed smooth at 30+ FPS.

C++ Dependencies: Standard libraries like dlib required complex C++ build tools.

Solution: Pivoted to a DeepFace/TensorFlow stack to ensure the application is highly portable and easier to deploy without heavy compiler requirements.

📁 Project Structure
Plaintext
SmartAttendance/
├── db/                  # Enrolled face images (e.g., Varshini.jpg)
├── live_app.py          # Main real-time application
├── attendance_log.csv   # Generated attendance reports
└── requirements.txt     # List of dependencies
📈 Future Improvements
Liveness Detection: Adding blink detection to prevent "photo spoofing" (using a photo of a person to mark attendance).

Vector Database Integration: Transitioning from a flat CSV to a vector database (like Milvus) to support thousands of employees.

Web Dashboard: Building a Streamlit-based UI for HR managers to visualize attendance trends.