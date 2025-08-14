import cv2
import mediapipe as mp
import pyautogui

# Mediapipe hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Screen size
screen_width, screen_height = pyautogui.size()

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw hand landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get tip of index finger (id=8)
            x_index = hand_landmarks.landmark[8].x
            y_index = hand_landmarks.landmark[8].y

            # Map to screen coordinates
            cursor_x = int(x_index * screen_width)
            cursor_y = int(y_index * screen_height)

            # Move mouse
            pyautogui.moveTo(cursor_x, cursor_y)

            # Detect click gesture: index and thumb close together
            x_thumb = hand_landmarks.landmark[4].x
            y_thumb = hand_landmarks.landmark[4].y

            distance = ((x_index - x_thumb)**2 + (y_index - y_thumb)**2)**0.5
            if distance < 0.05:  # threshold
                pyautogui.click()

    cv2.imshow("Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
