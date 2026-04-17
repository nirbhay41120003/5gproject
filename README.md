# Attendance System

Single-page Flask app for enrolling new faces, training a recognition model, running attendance scan, and viewing attendance logs.

## Features

- Add new faces from one webpage using automatic webcam capture
- Train model from captured dataset
- Start/stop continuous attendance scanning from webpage
- View and clear attendance log from webpage
- CSV-only storage for attendance entries

## Project Structure

- app.py: Flask API and process control
- capture.py: face capture utility (auto/manual mode)
- train.py: dataset to encodings model trainer
- run.py: continuous recognition and CSV logging
- index.html: single-page UI
- attendance_log.csv: attendance records
- encodings.pickle: trained face model

## Setup (Windows PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. If you are using conda env `5g` (recommended for this project), install face stack from conda-forge first:

```powershell
C:/Users/nirbh/Anaconda3/Scripts/conda.exe install -n 5g -c conda-forge -y dlib face_recognition opencv
```

3. Install pip dependencies:

```powershell
python -m pip install -r requirements.txt
```

4. Start app:

```powershell
python app.py
```

5. Open browser:

```text
http://localhost:5000
```

## Workflow

1. Add New Face
2. Enter student name and click Capture Faces
3. Train Model after at least one student is captured
4. Start Attendance to run continuous scan
5. Refresh Attendance Log to view latest entries
6. Stop Attendance when class session ends

## Attendance CSV Schema

Each row in attendance_log.csv:

- timestamp (ISO format)
- name
- confidence (0-1 value as string)

## Troubleshooting

- Webcam not opening:
	- Close other camera apps and retry
	- Check Windows camera permissions
- Training fails with missing dependency:
	- On Windows, install dlib and face_recognition from conda-forge first
	- Then run `python -m pip install -r requirements.txt`
- cv2/numpy import DLL error:
	- This can happen if user-level Python packages shadow conda packages
	- Install OpenCV in conda env: `conda install -n 5g -c conda-forge opencv`
	- Run commands in `5g` and set `PYTHONNOUSERSITE=1` when testing manually
- No faces captured:
	- Improve lighting and keep one face in frame
- Cannot start attendance:
	- Train model first so encodings.pickle exists
