# Hand Gesture Browser Control

Control your browser using hand gestures via webcam — no mouse, no keyboard.

Built with Python, OpenCV, and MediaPipe Hand Landmarker.

---

## Demo

| Gesture | Action |
|---|---|
| ☝️ 1 finger | Opens Claude |
| ✌️ 2 fingers | Opens ChatGPT |
| 🤟 3 fingers | Opens GitHub |
| 🖖 4 fingers | Opens LinkedIn |
| ✊ Fist | Closes all browsers |

---

## How It Works

1. **MediaPipe Hand Landmarker** detects 21 hand landmarks in real-time from webcam feed
2. **Custom finger-counting algorithm** classifies which fingers are raised:
   - Thumb detection uses Euclidean distance ratio (tip-to-pinky-base vs joint-to-pinky-base) — handles hand rotation correctly
   - Other fingers use per-finger leniency thresholds, tuned individually since fingers naturally curl differently depending on neighboring finger positions
3. **Debouncing** — gesture must be held for 20 consecutive frames before triggering, preventing accidental actions from quick hand movements
4. **Face detection** runs alongside hand tracking using OpenCV Haar Cascades
5. **PIL-based overlay** renders gesture status and labels on the live feed

---

## Tech Stack

- Python
- OpenCV — video capture, face detection
- MediaPipe — hand landmark detection
- PIL (Pillow) — text overlay rendering
- NumPy — frame array conversion

---

## Setup

```bash
pip install opencv-python mediapipe pillow numpy
python hand_gestures.py
```

The hand landmark model downloads automatically on first run.

Press `q` to quit.

---

## Note

The "Close all browsers" gesture (fist) uses PowerShell commands and is **Windows-only**. On macOS or Linux, this gesture will not close browser windows — all other gestures (opening links) work cross-platform.

---

## Customization

Edit the `GESTURE_ACTIONS` dictionary to map gestures to any URL:

```python
GESTURE_ACTIONS = {
    "1": ("https://claude.ai", "Opening Claude!"),
    "2": ("https://chat.openai.com", "Opening ChatGPT!"),
    ...
}
```

---

## Author

Jeet Makhija — [GitHub](https://github.com/jeet-43) · [LinkedIn](https://www.linkedin.com/in/jeet-makhija)
