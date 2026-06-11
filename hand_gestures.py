# Hand Gesture Control (jeet makhija)
#
# Gestures:
# 1 -> Claude
# 2 -> ChatGPT
# 3 -> GitHub (jeet-43)
# 4 -> LinkedIn (jeet-makhija)
# Fist -> Close all browsers

import os
import subprocess
import urllib.request
import webbrowser
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

MODEL_PATH = 'hand_mark.task'
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
HOLD_FRAMES = 20
WINDOW_NAME = "hand gesture (jeet makhija)"

GESTURE_ACTIONS = {
    "1": ("https://claude.ai", "Opening Claude!"),
    "2": ("https://chat.openai.com", "Opening ChatGPT!"),
    "3": ("https://github.com/jeet-43", "Opening GitHub!"),
    "4": ("https://www.linkedin.com/in/jeet-makhija", "Opening LinkedIn!"),
    "fist": (None, "Closing All!")
}


def download_model_if_needed():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Downloading...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("Download finished!")
        except Exception as e:
            print(f"Download failed: {e}")
            raise


def initialize_hand_detector():
    base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def calculate_fingers_up(landmarks, width, height):
    coords = [[int(pt.x * width), int(pt.y * height)] for pt in landmarks]
    fingers = []

    # Thumb check: tip (4) must be 1.15x further than joint (3) from pinky base (17) to prevent false positives in a fist
    d_tip = ((coords[4][0] - coords[17][0])**2 + (coords[4][1] - coords[17][1])**2)**0.5
    d_ip = ((coords[3][0] - coords[17][0])**2 + (coords[3][1] - coords[17][1])**2)**0.5
    fingers.append(1 if d_tip > d_ip * 1.15 else 0)

    # Other fingers: Index (8), Middle (12), Ring (16), Pinky (20)
    # Leniency: Ring curls a bit when Pinky is down; Pinky lifts slightly when Ring is up
    leniency = {8: 0.5, 12: 0.5, 16: 0.65, 20: 0.35}
    for tip in [8, 12, 16, 20]:
        pip = tip - 2
        mcp = tip - 3
        factor = leniency[tip]
        threshold = coords[pip][1] + (coords[mcp][1] - coords[pip][1]) * factor
        fingers.append(1 if coords[tip][1] < threshold else 0)

    return sum(fingers[1:]), fingers[0]


def close_all_browsers():
    print("Fist gesture -> closing browsers...")
    browsers = ['chrome', 'msedge', 'firefox', 'opera']
    for browser in browsers:
        subprocess.run(
            ['powershell', '-Command', f'Stop-Process -Name {browser} -Force -ErrorAction SilentlyContinue'],
            capture_output=True
        )


def main():
    download_model_if_needed()

    detector = initialize_hand_detector()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: webcam won't open")
        return

    try:
        font_small = ImageFont.truetype("C:/Windows/Fonts/impact.ttf", 14)
        font_medium = ImageFont.truetype("C:/Windows/Fonts/impact.ttf", 18)
    except Exception:
        print("Impact font not found, using default")
        font_small = font_medium = ImageFont.load_default()

    cv2.namedWindow(WINDOW_NAME)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

    current_gesture = ""
    gesture_hold_count = 0
    last_triggered_gesture = ""

    print("Running... Press 'q' to quit")

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to get frame")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        for (x, y, fw, fh) in faces:
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), cv2.FILLED)

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        draw.text(
            (10, 10),
            '1=Claude | 2=ChatGPT | 3=GitHub | 4=LinkedIn | Fist=CloseAll',
            font=font_small,
            fill=(0, 0, 0)
        )

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                finger_count, thumb_up = calculate_fingers_up(hand_landmarks, w, h)
                detected_gesture = "fist" if (finger_count == 0 and not thumb_up) else str(finger_count)

                draw.text(
                    (10, 32),
                    f'Fingers: {finger_count} | Gesture: {detected_gesture}',
                    font=font_medium,
                    fill=(0, 0, 0)
                )

                if detected_gesture == current_gesture:
                    gesture_hold_count += 1
                else:
                    current_gesture = detected_gesture
                    gesture_hold_count = 0
                    last_triggered_gesture = ""

                if gesture_hold_count == HOLD_FRAMES and last_triggered_gesture != detected_gesture:
                    last_triggered_gesture = detected_gesture

                    if detected_gesture in GESTURE_ACTIONS:
                        url, _ = GESTURE_ACTIONS[detected_gesture]
                        if url:
                            webbrowser.open_new_tab(url)
                        elif detected_gesture == "fist":
                            close_all_browsers()

                if detected_gesture in GESTURE_ACTIONS and gesture_hold_count >= HOLD_FRAMES:
                    msg = GESTURE_ACTIONS[detected_gesture][1]
                    draw.text(
                        (10, 56),
                        msg,
                        font=font_medium,
                        fill=(0, 0, 0)
                    )
        else:
            current_gesture = ""
            gesture_hold_count = 0
            last_triggered_gesture = ""

        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()