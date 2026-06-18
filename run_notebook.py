import json
import os
import subprocess
import sys
import venv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_DIR = PROJECT_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
LOG_PATH = PROJECT_ROOT / "notebook_run.log"
CELL_LOG_DIR = PROJECT_ROOT / "cell_outputs"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def close(self):
        for stream in self.streams:
            close = getattr(stream, "close", None)
            if callable(close):
                close()


def ensure_venv() -> None:
    if os.environ.get("RUN_NOTEBOOK_IN_VENV") == "1":
        return

    if not VENV_PYTHON.exists():
        print(f"Creating virtual environment at {VENV_DIR}", flush=True)
        venv.create(VENV_DIR, with_pip=True)
        subprocess.run([str(VENV_PYTHON), "-m", "pip", "install", "-r", "requirements.txt"], check=True, cwd=PROJECT_ROOT)

    os.environ["RUN_NOTEBOOK_IN_VENV"] = "1"
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(Path(__file__).resolve())])

try:
    import matplotlib
except ModuleNotFoundError:
    matplotlib = None
else:
    matplotlib.use("Agg")


def main() -> None:
    ensure_venv()
    CELL_LOG_DIR.mkdir(exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)
        try:
            print(f"Python executable: {sys.executable}", flush=True)
            print(f"Writing notebook output to: {LOG_PATH}", flush=True)
            notebook = json.loads((PROJECT_ROOT / "ECG_Arrhythmia_CNN_LSTM.ipynb").read_text())
            namespace = {}

            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue

                source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
                cell_id = cell.get("id", f"cell-{index}")
                cell_log_path = CELL_LOG_DIR / f"{index:02d}_{cell_id}.log"
                print(f"===== RUNNING CODE CELL {index} {cell_id} =====", flush=True)
                with cell_log_path.open("w", encoding="utf-8") as cell_log:
                    cell_stdout = Tee(original_stdout, log_file, cell_log)
                    cell_stderr = Tee(original_stderr, log_file, cell_log)
                    prev_stdout = sys.stdout
                    prev_stderr = sys.stderr
                    sys.stdout = cell_stdout
                    sys.stderr = cell_stderr
                    try:
                        exec(compile(source, f"cell_{index}", "exec"), namespace)
                    finally:
                        sys.stdout = prev_stdout
                        sys.stderr = prev_stderr
                print(f"===== FINISHED CODE CELL {index} {cell_id} =====", flush=True)

            print("FULL NOTEBOOK EXECUTION COMPLETE", flush=True)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
