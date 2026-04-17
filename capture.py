import cv2
import argparse
from datetime import datetime
import time
import sys
from pathlib import Path
import re


BASE_DIR = Path(__file__).resolve().parent


def _resolve_cascade_path():
    file_name = "haarcascade_frontalface_default.xml"
    candidates = []

    # Some OpenCV builds expose this helper path.
    cv2_data = getattr(cv2, "data", None)
    if cv2_data is not None:
        haar_dir = getattr(cv2_data, "haarcascades", None)
        if haar_dir:
            candidates.append(Path(haar_dir) / file_name)

    # Common fallback paths across pip/conda OpenCV distributions.
    try:
        cv2_dir = Path(cv2.__file__).resolve().parent
        candidates.append(cv2_dir / "data" / file_name)
    except Exception:
        pass

    prefix = Path(sys.prefix)
    candidates.append(prefix / "Library" / "etc" / "haarcascades" / file_name)
    candidates.append(prefix / "Library" / "share" / "opencv4" / "haarcascades" / file_name)
    candidates.append(prefix / "share" / "opencv4" / "haarcascades" / file_name)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None

def create_folder(name):
    dataset_folder = BASE_DIR / "dataset"
    dataset_folder.mkdir(parents=True, exist_ok=True)
    
    person_folder = dataset_folder / name
    person_folder.mkdir(parents=True, exist_ok=True)
    return person_folder


def _detect_face_count(frame, detector):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    return len(faces)


def capture_photos_manual(name, camera_index=0):
    folder = create_folder(name)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return 1

    time.sleep(2)
    photo_count = 0
    print(f"Taking photos for {name}. Press SPACE to capture, 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            cap.release()
            cv2.destroyAllWindows()
            return 1
        cv2.imshow('Capture', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # Space key
            photo_count += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{name}_{timestamp}.jpg"
            filepath = folder / filename
            ok = cv2.imwrite(str(filepath), frame)
            if not ok:
                print(f"Failed to save photo: {filepath}")
                cap.release()
                cv2.destroyAllWindows()
                return 1
            print(f"Photo {photo_count} saved: {filepath}")
        elif key == ord('q'):  # Q key
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Capture finished. Total photos saved: {photo_count}")
    return 0


def capture_photos_auto(name, count=20, interval_ms=300, camera_index=0):
    folder = create_folder(name)
    cascade_path = _resolve_cascade_path()
    if cascade_path is None:
        print("Error: Could not find haarcascade_frontalface_default.xml in this OpenCV installation.")
        return 1

    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print(f"Error: Could not load Haar cascade face detector from: {cascade_path}")
        return 1

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return 1

    time.sleep(1.5)
    saved = 0
    attempts = 0
    max_attempts = max(120, count * 40)

    print(f"Auto-capture started for {name}. target={count}, interval_ms={interval_ms}, camera={camera_index}")
    while saved < count and attempts < max_attempts:
        attempts += 1
        ret, frame = cap.read()
        if not ret:
            continue

        faces = _detect_face_count(frame, detector)
        if faces == 1:
            saved += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filepath = folder / f"{name}_{timestamp}.jpg"
            ok = cv2.imwrite(str(filepath), frame)
            if not ok:
                print(f"Error: Failed to save image at {filepath}")
                cap.release()
                return 1
            print(f"Saved {saved}/{count}: {filepath.name}")
            time.sleep(interval_ms / 1000)

    cap.release()

    if saved == 0:
        print("Error: No valid single-face frames captured. Improve lighting or camera angle.")
        return 1

    if saved < count:
        print(f"Warning: Partial capture. Saved {saved}/{count} images.")
        return 2

    print(f"Capture finished successfully. Saved {saved}/{count} images.")
    return 0


def is_valid_name(name):
    return bool(re.fullmatch(r"[A-Za-z0-9_\- ]{2,50}", name))


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Capture student face images")
    parser.add_argument("name", help="Student name")
    parser.add_argument("--auto", action="store_true", help="Enable automatic capture mode")
    parser.add_argument("--count", type=int, default=20, help="Target image count in auto mode")
    parser.add_argument("--interval", type=int, default=300, help="Interval between auto captures in milliseconds")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    return parser.parse_args(argv)

if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    name = args.name.strip()
    if not is_valid_name(name):
        print("Invalid name. Use letters, numbers, spaces, _ or - (2-50 chars).")
        sys.exit(1)

    count = max(5, min(50, args.count))
    interval = max(120, min(2000, args.interval))
    camera_index = max(0, args.camera)

    if args.auto:
        sys.exit(capture_photos_auto(name, count=count, interval_ms=interval, camera_index=camera_index))
    sys.exit(capture_photos_manual(name, camera_index=camera_index))
