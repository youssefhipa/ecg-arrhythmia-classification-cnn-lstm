# ECG Arrhythmia Classification with 1-D CNN and LSTM

This project compares two deep learning models for binary ECG arrhythmia detection on the MIT-BIH Arrhythmia Database:

- `1-D CNN` for local waveform pattern learning
- `LSTM` for temporal sequence modeling

The repository includes the notebook, source dataset files, exported reports, trained models, figures, and run logs used to produce the final results.

## Contents

- `ECG_Arrhythmia_CNN_LSTM.ipynb` - main notebook
- `mitdb/` - MIT-BIH Arrhythmia Database records
- `outputs/` - generated reports, plots, models, and logs
- `run_notebook.py` - notebook execution script
- `requirements.txt` - Python dependencies

## Summary

- Task: normal vs abnormal beat classification
- Models: CNN and LSTM
- Best reported test AUC: `0.8303` for LSTM

