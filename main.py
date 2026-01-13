import cv2
import mediapipe as mp
import math

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

def angle(p1, p2):
    return math.degrees(math.atan2(p2.y - p1.y, p2.x - p1.x))

def detect_gesture(landmarks):
    """
    Robust rule-based gesture detection.
    Gestures:
    - Fist
    - Open Palm
    - Thumbs Up
    - Thumbs Down
    """

    # ---- Finger states (ignore thumb first) ----
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    open_fingers = 0
    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks[tip].y < landmarks[pip].y:
            open_fingers += 1

    # ---- Fist & Open Palm (MOST STABLE) ----
    if open_fingers == 0:
        base_state = "Fist"
    elif open_fingers == 4:
        base_state = "Open Palm"
    else:
        base_state = "Unknown"

    # ---- Thumb direction using angle ----
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]

    thumb_angle = angle(thumb_ip, thumb_tip)

    thumb_up = -120 < thumb_angle < -60
    thumb_down = 60 < thumb_angle < 120

    # ---- Final decision ----
    if base_state == "Fist" and thumb_up:
        return "Thumbs Up"
    elif base_state == "Fist" and thumb_down:
        return "Thumbs Down"
    elif base_state == "Fist":
        return "Fist"
    elif base_state == "Open Palm":
        return "Open Palm"
    else:
        return "Gesture"

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)
    gesture = "No Hand Detected"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            gesture = detect_gesture(hand_landmarks.landmark)

    cv2.putText(
        frame,
        f"Gesture: {gesture}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Hand Gesture Recognition - Syntecxhub", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
