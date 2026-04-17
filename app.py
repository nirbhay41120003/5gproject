from flask import Flask, jsonify, request, send_file
import csv
from datetime import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
ATTENDANCE_LOG_PATH = BASE_DIR / "attendance_log.csv"
ENCODINGS_PATH = BASE_DIR / "encodings.pickle"
DATASET_PATH = BASE_DIR / "dataset"

RUN_STATE = {
    "process": None,
    "started_at": None,
    "last_error": "",
}


def _json(success, message, status=200, data=None, stdout="", stderr=""):
    payload = {
        "success": success,
        "message": message,
        "data": data or {},
    }
    if stdout:
        payload["stdout"] = stdout
    if stderr:
        payload["stderr"] = stderr
    return jsonify(payload), status


def _run_script(script_name, args=None, timeout=120):
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        return {
            "ok": False,
            "message": f"Script not found: {script_name}",
            "stdout": "",
            "stderr": "",
            "returncode": None,
        }

    cmd = [sys.executable, str(script_path)]
    if args:
        cmd.extend(args)

    try:
        run_env = os.environ.copy()
        run_env["PYTHONNOUSERSITE"] = "1"
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(BASE_DIR),
            env=run_env,
        )
    except subprocess.TimeoutExpired as ex:
        return {
            "ok": False,
            "message": f"Script timed out after {timeout} seconds: {script_name}",
            "stdout": ex.stdout or "",
            "stderr": ex.stderr or "",
            "returncode": None,
        }
    except Exception as ex:
        return {
            "ok": False,
            "message": f"Failed to run script {script_name}: {ex}",
            "stdout": "",
            "stderr": "",
            "returncode": None,
        }

    return {
        "ok": result.returncode == 0,
        "message": "Success" if result.returncode == 0 else "Script exited with error",
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
        "returncode": result.returncode,
    }


def _is_valid_name(name):
    return bool(re.fullmatch(r"[A-Za-z0-9_\- ]{2,50}", name))


def _count_dataset_images():
    if not DATASET_PATH.exists():
        return {"total_images": 0, "students": 0}

    total_images = 0
    students = 0
    for person_dir in DATASET_PATH.iterdir():
        if not person_dir.is_dir():
            continue
        students += 1
        total_images += sum(1 for p in person_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return {"total_images": total_images, "students": students}


def _is_run_active():
    process = RUN_STATE["process"]
    return process is not None and process.poll() is None


def _ensure_log_file():
    if not ATTENDANCE_LOG_PATH.exists():
        ATTENDANCE_LOG_PATH.write_text("", encoding="utf-8")

@app.route('/')
def home():
    return send_file(str(BASE_DIR / 'index.html'))


@app.route('/health')
def health():
    return _json(True, "Server is healthy", data={"status": "ok"})


@app.route('/status')
def status():
    dataset_stats = _count_dataset_images()
    running = _is_run_active()
    started_at = RUN_STATE["started_at"].isoformat() if RUN_STATE["started_at"] else None
    return _json(
        True,
        "Status fetched",
        data={
            "model_ready": ENCODINGS_PATH.exists(),
            "attendance_running": running,
            "attendance_started_at": started_at,
            "dataset": dataset_stats,
            "last_error": RUN_STATE["last_error"],
        },
    )


@app.route('/capture/<name>', methods=['GET', 'POST'])
def capture_image(name):
    cleaned_name = name.strip()
    if not _is_valid_name(cleaned_name):
        return _json(False, "Invalid name. Use letters, numbers, spaces, _ or - (2-50 chars).", status=400)

    target_count = 20
    interval_ms = 300
    camera_index = 0
    if request.method == 'POST' and request.is_json:
        body = request.get_json(silent=True) or {}
        target_count = int(body.get("target_count", target_count))
        interval_ms = int(body.get("interval_ms", interval_ms))
        camera_index = int(body.get("camera_index", camera_index))

    target_count = max(5, min(50, target_count))
    interval_ms = max(120, min(2000, interval_ms))

    result = _run_script(
        'capture.py',
        [cleaned_name, '--auto', '--count', str(target_count), '--interval', str(interval_ms), '--camera', str(camera_index)],
        timeout=900,
    )
    status_code = 200 if result["ok"] else 500
    return _json(
        result["ok"],
        "Image capture complete." if result["ok"] else f"Image capture failed. {result['message']}",
        status=status_code,
        data={"returncode": result["returncode"]},
        stdout=result["stdout"],
        stderr=result["stderr"],
    )


@app.route('/train', methods=['GET', 'POST'])
def train_model():
    result = _run_script('train.py', timeout=1200)
    status_code = 200 if result["ok"] else 500
    return _json(
        result["ok"],
        "Model training complete." if result["ok"] else f"Model training failed. {result['message']}",
        status=status_code,
        data={"returncode": result["returncode"]},
        stdout=result["stdout"],
        stderr=result["stderr"],
    )


@app.route('/run-start', methods=['POST'])
def run_attendance_start():
    if _is_run_active():
        return _json(True, "Attendance already running")

    if not ENCODINGS_PATH.exists():
        return _json(False, "Model not trained yet. Please train first.", status=400)

    try:
        run_env = os.environ.copy()
        run_env["PYTHONNOUSERSITE"] = "1"
        process = subprocess.Popen(
            [sys.executable, str(BASE_DIR / 'run.py'), '--show-window'],
            cwd=str(BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=run_env,
        )
        RUN_STATE["process"] = process
        RUN_STATE["started_at"] = datetime.now()
        RUN_STATE["last_error"] = ""
        return _json(True, "Attendance started. Camera window should open (press Q in that window to stop).", data={"pid": process.pid})
    except Exception as ex:
        RUN_STATE["last_error"] = str(ex)
        return _json(False, f"Failed to start attendance: {ex}", status=500)


@app.route('/run-stop', methods=['POST'])
def run_attendance_stop():
    process = RUN_STATE["process"]
    if process is None or process.poll() is not None:
        RUN_STATE["process"] = None
        RUN_STATE["started_at"] = None
        return _json(True, "Attendance is not running")

    try:
        process.terminate()
        process.wait(timeout=8)
    except Exception:
        process.kill()
    finally:
        RUN_STATE["process"] = None
        RUN_STATE["started_at"] = None

    return _json(True, "Attendance stopped")


@app.route('/run', methods=['GET'])
def run_attendance_once_compat():
    if not ENCODINGS_PATH.exists():
        return _json(False, "Model not trained yet. Please train first.", status=400)
    result = _run_script('run.py', args=['--duration', '20'], timeout=40)
    status_code = 200 if result["ok"] else 500
    return _json(
        result["ok"],
        "Attendance quick run complete." if result["ok"] else f"Attendance run failed. {result['message']}",
        status=status_code,
        data={"returncode": result["returncode"]},
        stdout=result["stdout"],
        stderr=result["stderr"],
    )

@app.route('/attendance-log')
def check_attendance():
    attendance_log = []
    _ensure_log_file()

    with ATTENDANCE_LOG_PATH.open('r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                attendance_log.append(row)

    attendance_log.reverse()

    return _json(True, "Attendance log fetched", data={"rows": attendance_log})


@app.route('/attendance-log/clear', methods=['POST'])
def clear_attendance():
    _ensure_log_file()
    ATTENDANCE_LOG_PATH.write_text("", encoding="utf-8")
    return _json(True, "Attendance log cleared")


@app.route('/shutdown', methods=['POST'])
def shutdown_cleanup():
    if _is_run_active():
        try:
            RUN_STATE["process"].terminate()
        except Exception:
            pass
    return _json(True, "Shutdown cleanup complete")

if __name__ == '__main__':
    DATASET_PATH.mkdir(parents=True, exist_ok=True)
    _ensure_log_file()
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
