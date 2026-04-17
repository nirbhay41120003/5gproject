import argparse
import csv
from datetime import datetime
import pickle
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
ENCODINGS_PATH = BASE_DIR / "encodings.pickle"
ATTENDANCE_LOG_PATH = BASE_DIR / "attendance_log.csv"

SHOULD_STOP = False


def handle_signal(_sig, _frame):
    global SHOULD_STOP
    SHOULD_STOP = True


def load_encodings():
    if not ENCODINGS_PATH.exists():
        print("Error: encodings.pickle not found. Train model first.")
        return None

    with ENCODINGS_PATH.open("rb") as f:
        payload = pickle.load(f)

    names = payload.get("names", [])
    encodings = payload.get("encodings", [])
    if not names or not encodings:
        print("Error: encodings.pickle is empty or invalid. Re-train model.")
        return None

    return names, encodings


def ensure_log_file():
    if not ATTENDANCE_LOG_PATH.exists():
        ATTENDANCE_LOG_PATH.write_text("", encoding="utf-8")


def append_log(name, confidence):
    ensure_log_file()
    now = datetime.now().isoformat(timespec="seconds")
    with ATTENDANCE_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([now, name, f"{confidence:.3f}"])


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run continuous face attendance")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--duration", type=int, default=0, help="Optional duration in seconds (0 means continuous)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Face distance threshold")
    parser.add_argument("--cooldown", type=int, default=45, help="Per-person cooldown for duplicate logs")
    parser.add_argument("--show-window", action="store_true", help="Show live camera preview window")
    parser.add_argument("--window-name", default="Attendance Scan", help="OpenCV preview window title")
    return parser.parse_args(argv)


def main(argv):
    try:
        import face_recognition
    except Exception:
        print("Error: face_recognition is not installed. Install dependencies from requirements.txt")
        return 1

    parsed = parse_args(argv)
    loaded = load_encodings()
    if loaded is None:
        return 1

    known_names, known_encodings = loaded
    known_encodings = np.array(known_encodings)

    cap = cv2.VideoCapture(parsed.camera)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return 1

    print("Attendance run started")
    print(
        f"Config: duration={parsed.duration or 'continuous'}s, threshold={parsed.threshold}, cooldown={parsed.cooldown}s"
    )

    window_enabled = parsed.show_window
    if window_enabled:
        try:
            cv2.namedWindow(parsed.window_name, cv2.WINDOW_NORMAL)
        except cv2.error:
            print("Warning: Could not create preview window. Continuing headless mode.")
            window_enabled = False

    started = time.time()
    last_heartbeat = 0.0
    last_logged = {}

    while not SHOULD_STOP:
        if parsed.duration > 0 and (time.time() - started) >= parsed.duration:
            print("Duration reached. Stopping run.")
            break

        ok, frame = cap.read()
        if not ok:
            continue

        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small)
        drawn_faces = []
        if face_locations:
            encodings = face_recognition.face_encodings(rgb_small, face_locations)
            for face_encoding, face_location in zip(encodings, face_locations):
                label = "Unknown"
                confidence = None
                distances = face_recognition.face_distance(known_encodings, face_encoding)
                if len(distances) == 0:
                    drawn_faces.append((face_location, label, confidence))
                    continue

                best_index = int(np.argmin(distances))
                best_distance = float(distances[best_index])
                if best_distance > parsed.threshold:
                    drawn_faces.append((face_location, label, confidence))
                    continue

                matched_name = known_names[best_index]
                confidence = max(0.0, 1.0 - best_distance)
                label = matched_name
                now = time.time()

                drawn_faces.append((face_location, label, confidence))

                previous = last_logged.get(matched_name, 0)
                if now - previous < parsed.cooldown:
                    continue

                append_log(matched_name, confidence)
                last_logged[matched_name] = now
                print(f"Logged attendance: {matched_name} ({confidence:.2%})")

        if time.time() - last_heartbeat >= 10:
            print("Heartbeat: attendance process active")
            last_heartbeat = time.time()

        if window_enabled:
            for (top, right, bottom, left), label, confidence in drawn_faces:
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                color = (0, 200, 0) if label != "Unknown" else (0, 120, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                if confidence is None:
                    display = label
                else:
                    display = f"{label} {confidence * 100:.1f}%"
                cv2.putText(
                    frame,
                    display,
                    (left, max(22, top - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            cv2.putText(
                frame,
                "Press Q to stop attendance scan",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (30, 220, 220),
                2,
            )

            try:
                cv2.imshow(parsed.window_name, frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    print("Q pressed. Stopping run.")
                    break
            except cv2.error:
                print("Warning: Preview window unavailable during run. Switching to headless mode.")
                window_enabled = False

    cap.release()
    if parsed.show_window:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    print("Attendance run stopped")
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_signal)
    sys.exit(main(sys.argv[1:]))
