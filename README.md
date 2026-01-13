# Hand Gesture Recognition using MediaPipe & OpenCV

This project is developed as part of the **Syntecxhub Artificial Intelligence Internship Program**.

##  Project Description
The system detects hand landmarks in real time using a webcam and classifies simple hand gestures such as **Thumbs Up**,**Thumbs Down**, **Fist**, and **Open Palm**. Detected gestures are displayed live on the video feed.

##  Technologies Used
- Python
- OpenCV
- MediaPipe
- NumPy

## How to Run the Project
1. Clone the repository
2. Install dependencies:
pip install -r requirements.txt


3. Run the application:
python main.py

4. Press **Q** to exit.

## Features
- Real-time hand detection
- Gesture classification:
   Thumbs Up

   Thumbs Down

   Fist

   Open Palm

- Webcam-based live demo

- Clean and beginner-friendly implementation

## Note on Accuracy

This project uses rule-based gesture recognition based on 2D hand landmarks.
Minor misclassifications may occur due to:

Hand orientation

Camera angle

Lighting conditions

Such behavior is expected in real-time vision systems without trained machine learning models.