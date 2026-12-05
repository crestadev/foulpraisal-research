"""Checks before the service starts: python -m service.preflight  (from the lab directory).

Prints what is missing and how to fix it. Exit code 1 means the service cannot start. Warnings do not stop it.
"""
import importlib.util
import os
import socket
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
TO_START = {"fastapi": "fastapi", "uvicorn": "uvicorn", "multipart": "python-multipart", "numpy": "numpy", "cv2": "opencv-python"}
TO_ANALYSE = {"torch": "torch", "torchvision": "torchvision", "ultralytics": "ultralytics", "torchreid": "torchreid", "PIL": "pillow",
              "imageio_ffmpeg": "imageio-ffmpeg"}
WEIGHTS = {"player and ball detector": ("using_models", "yolo_detection", "best.pt"),
           "appearance model": ("using_models", "reid", "osnet_x0_25_soccernet.pth")}


def missing(modules):
    return [package for module, package in modules.items() if importlib.util.find_spec(module) is None]


def port_in_use(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def check(env=os.environ, version=sys.version_info):
    """Returns (errors, warnings) as lists of messages."""
    errors, warnings = [], []
    if tuple(version[:2]) < (3, 10):
        errors.append(f"Python {version[0]}.{version[1]} is too old. Use Python 3.10 or newer (set FOULPRAISAL_PYTHON to its python.exe).")
    need = missing(TO_START)
    if need:
        errors.append("These packages are not installed for this Python: " + ", ".join(need) + ".\n"
                      f"    Install them:  \"{sys.executable}\" -m pip install -r \"{LAB / 'requirements.txt'}\"\n"
                      "    If they are installed in a separate folder, set FOULPRAISAL_SITE to that folder.")
    need = missing(TO_ANALYSE) if not need else []
    if need:
        warnings.append("Videos cannot be analysed until these packages are installed: " + ", ".join(need) + ".")
    original = env.get("FOULPRAISAL_ORIGINAL_AI")
    if not original:
        warnings.append("FOULPRAISAL_ORIGINAL_AI is not set, so videos cannot be analysed. Point it at the \"ai\" folder of the original application:\n"
                        "    Command Prompt:  set FOULPRAISAL_ORIGINAL_AI=C:\\path\\to\\original\\ai\n"
                        "    PowerShell:      $env:FOULPRAISAL_ORIGINAL_AI = \"C:\\path\\to\\original\\ai\"")
    elif not Path(original).is_dir():
        warnings.append(f"FOULPRAISAL_ORIGINAL_AI points at a folder that does not exist: {original}")
    else:
        for name, parts in WEIGHTS.items():
            if not Path(original, *parts).is_file():
                warnings.append(f"The {name} was not found at {Path(original, *parts)}. Videos cannot be analysed without it.")
    if not (LAB / "frontend" / "dist" / "index.html").is_file():
        warnings.append("The web interface has not been built, so only the API will be served. Build it once:  cd lab\\frontend  then  npm install  and  npm run build")
    host, port = env.get("FOULPRAISAL_HOST", "127.0.0.1"), int(env.get("FOULPRAISAL_PORT", "8765"))
    if port_in_use("127.0.0.1" if host in ("0.0.0.0", "") else host, port):
        errors.append(f"Port {port} is already in use. The Research Lab may already be running: open http://127.0.0.1:{port}/\n"
                      "    To use another port, set FOULPRAISAL_PORT.")
    return errors, warnings


def main():
    errors, warnings = check()
    print(f"[start] Python {sys.version.split()[0]} at {sys.executable}")
    for w in warnings:
        print(f"[start] Warning: {w}")
    for e in errors:
        print(f"[start] Cannot start: {e}")
    if errors:
        return 1
    port = os.environ.get("FOULPRAISAL_PORT", "8765")
    print(f"[start] Starting the Research Lab. Open http://127.0.0.1:{port}/ in your browser. Press Ctrl+C here to stop it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
