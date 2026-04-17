import pickle
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
ENCODINGS_PATH = BASE_DIR / "encodings.pickle"


def main():
    try:
        import face_recognition
    except Exception:
        print("Error: face_recognition is not installed. Install dependencies from requirements.txt")
        return 1

    if not DATASET_DIR.exists():
        print("Error: dataset folder does not exist. Capture faces first.")
        return 1

    image_paths = []
    for person_dir in sorted(DATASET_DIR.iterdir()):
        if not person_dir.is_dir():
            continue
        for img in sorted(person_dir.iterdir()):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                image_paths.append((person_dir.name, img))

    if not image_paths:
        print("Error: No images found in dataset folder. Capture faces first.")
        return 1

    known_names = []
    known_encodings = []
    skipped = 0

    for person_name, img_path in image_paths:
        try:
            image = face_recognition.load_image_file(str(img_path))
            face_locations = face_recognition.face_locations(image)
            if len(face_locations) != 1:
                skipped += 1
                print(f"Skipped {img_path.name}: expected 1 face, found {len(face_locations)}")
                continue

            encoding = face_recognition.face_encodings(image, face_locations)[0]
            known_encodings.append(encoding)
            known_names.append(person_name)
        except Exception as ex:
            skipped += 1
            print(f"Skipped {img_path.name}: {ex}")

    if not known_encodings:
        print("Error: No valid face encodings generated. Re-capture clearer images.")
        return 1

    payload = {
        "names": known_names,
        "encodings": known_encodings,
        "trained_at": datetime.now().isoformat(),
    }

    tmp_path = ENCODINGS_PATH.with_suffix(".pickle.tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(payload, f)
    tmp_path.replace(ENCODINGS_PATH)

    print(
        f"Training complete. Encodings={len(known_encodings)}, Skipped={skipped}, Students={len(set(known_names))}"
    )
    print(f"Saved model: {ENCODINGS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
