# ECG Arrhythmia Classification: 1-D CNN vs LSTM

Advanced Machine Learning course project (GIU Berlin) comparing a 1-D CNN against an LSTM
for binary arrhythmia detection (normal vs. abnormal beat) on the MIT-BIH Arrhythmia Database,
with a record-level held-out test split, a documented hyperparameter search, and an honest
account of where one of the two models actually failed.

## Why this is interesting

Most "ECG classification" projects report a single accuracy number. This one is worth reading
because of what it does *not* hide:

- **Record-level, not window-level, train/test split.** Training/validation uses only the
  1xx-numbered MIT-BIH records; the 2xx records are held out entirely for testing — so the
  same patient's beats never leak across the split, which is the difference between a real
  generalization test and an inflated accuracy number.
- **Severe class imbalance handled explicitly**, not ignored: a 25.9:1 (train) and 6.0:1
  (test) Normal:Abnormal ratio, addressed with `class_weight='balanced'`, per-window z-score
  normalization, and early stopping tuned against **F1**, not accuracy — because a model that
  always predicts "Normal" scores 85.7% accuracy while catching zero arrhythmias.
- **The CNN's failure is reported, not hidden.** The best CNN configuration hit 0.857 test
  accuracy but **Sensitivity = 0.0 (TP = 0)** — textbook majority-class collapse. Its
  AUC-ROC of 0.661 (well above 0.5) shows the model *did* learn discriminative signal, but the
  decision threshold and the limited 3-epoch search budget kept it from ever crossing into the
  minority class. That diagnosis (imbalance dynamics + threshold miscalibration, not "the
  model doesn't work") is the actual point of the comparison.
- **The LSTM wins on the metric that matters clinically.** By reshaping each 1,800-sample
  window into 30 sub-segments of 60 samples, the LSTM reached **AUC-ROC 0.830, Sensitivity
  0.600, F1 0.529** — correctly flagging 5,078 of 8,460 abnormal beats — while training in
  12.5s versus the CNN's 32.8s (though the CNN is ~6x faster at inference).

## Models

| | 1-D CNN | LSTM |
|---|---|---|
| Input | Raw `(1800, 1)` waveform | Reshaped `(30, 60)` sub-segments |
| Architecture | 2× `Conv1D → BatchNorm → MaxPool` → `GlobalAveragePooling1D` → Dense | 2-layer `LSTM(32)` → Dense |
| Params | 10,993 | 21,313 |
| Test AUC-ROC | 0.661 | **0.830** |
| Test Sensitivity | 0.000 | **0.600** |
| Test F1 | 0.000 | **0.529** |

Both models share the same training protocol: `class_weight='balanced'`, `EarlyStopping`,
`ReduceLROnPlateau`, trained on a balanced 2,000-window subset with a 500-window subset used
for hyperparameter search (manual coordinate-wise search over conv/LSTM depth, filters/units,
kernel size, activation, optimizer, learning rate, and dropout).

## Contents

- `ECG_Arrhythmia_CNN_LSTM.ipynb` — main notebook: data prep, EDA, CNN + LSTM search/training,
  evaluation, and full written discussion of results
- `mitdb/` — MIT-BIH Arrhythmia Database records (PhysioNet, via `wfdb`)
- `outputs/` — generated plots, trained models (`.keras`), and the exported report
- `run_notebook.py` — headless notebook execution script
- `requirements.txt` — Python dependencies

## Tech stack

TensorFlow/Keras (Apple Metal-accelerated), `wfdb` (PhysioNet ECG I/O), scikit-learn (metrics),
pandas/NumPy, Jupyter.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook ECG_Arrhythmia_CNN_LSTM.ipynb
# or, headless:
python run_notebook.py
```

## What this demonstrates

Correct evaluation methodology under class imbalance (record-level splitting, F1/AUC over
accuracy, confusion-matrix-level reporting) and the judgment to diagnose *why* a model failed
rather than just report that it did — the difference between running two architectures and
actually evaluating them.
