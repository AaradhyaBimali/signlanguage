# Sign Language Recognition

A real-time sign language recognition project using **MediaPipe** for hand
landmark detection and a **TensorFlow/Keras LSTM** model for sequence
classification.

## How it works

1. `code/collectdata.py` captures webcam frames, extracts hand landmarks with
   MediaPipe, and saves sequences to `code/image/<label>/`.
2. `code/trainmodel.py` loads those sequences and trains an LSTM classifier.
3. `code/app.py` loads the trained model (`code/model.json` + `code/model.h5`)
   and predicts signs from the webcam in real time.

## Project structure

| File | Purpose |
|---|---|
| `code/collectdata.py` | Record landmark sequences for each sign |
| `code/trainmodel.py` | Train the LSTM model |
| `code/app.py` | Run real-time prediction |
| `code/data.py` | Dataset loading and preprocessing |
| `code/function.py` | Shared MediaPipe/landmark helpers |
| `code/main.py` | MediaPipe detection utilities |

> The captured image dataset, `model.json`, and `model.h5` are **not** included
> in this repository. Collect data and train the model before running `app.py`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Usage

```bash
cd code

# 1. Collect training data (edit the label/sequence settings first)
python3 collectdata.py

# 2. Train the model
python3 trainmodel.py

# 3. Run real-time recognition
python3 app.py
```

A webcam is required. Press `q` in the OpenCV window to quit.

## Requirements

- Python 3.9–3.11 (MediaPipe and TensorFlow wheels may not support newer versions)
- A working webcam

## License

MIT
