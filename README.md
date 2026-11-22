# SignSpeak: Real-Time Indian Sign Language Word Recognition with Text & Speech Output

A lightweight, real-time Indian Sign Language (ISL) recognition system built for college project demonstrations and accessibility applications. The pipeline extracts 21 3D hand landmarks via MediaPipe Hands, normalizes them for translation and scale invariance, classifies signs via Random Forest / MLP, smooths temporal predictions with a hysteresis state machine, and speaks translated words aloud via offline text-to-speech.

---

## 1. System Architecture

```mermaid
flowchart LR
    CAM[Webcam / Kaggle Frames] --> MP[MediaPipe Hands]
    MP --> NORM[Wrist Translation & Scale Normalization]
    NORM -->|"63 features"| MODEL[Random Forest / MLP Classifier]
    MODEL -->|"Label + Confidence"| SB[SentenceBuilder State Machine]
    SB -->|"Committed Word"| TTS[Background pyttsx3 Thread]
    SB -->|"Running Text"| HUD[OpenCV Real-Time HUD Overlay]
```

- **Feature Representation:** 21 landmarks $\times$ $(x, y, z) = 63$ float features. Landmark 0 (wrist) is set as origin; all vectors are divided by maximum Euclidean distance from the wrist to achieve complete scale- and distance-invariance.
- **Inference Latency:** CPU-only inference runs at 25–35 FPS on standard Intel Core i5 processors without requiring GPU or CUDA.
- **Temporal Smoothing:** `SentenceBuilder` requires a sign to dominate $\ge 11$ of the last 15 frames at $\ge 75\%$ confidence before committing, preventing flicker and false triggers.

---

## 2. Environment Setup

### Option A: Using the Isolated Virtual Environment (Pre-configured)
The project environment is already configured in `.venv`:
```powershell
cd "C:\Users\srikar kulkarni\.gemini\antigravity\scratch\isl_translator"
.\.venv\Scripts\activate
```

### Option B: Fresh Setup via Conda
```bash
conda create -n slt-env python=3.10 -y
conda activate slt-env
cd "C:\Users\srikar kulkarni\.gemini\antigravity\scratch\isl_translator"
pip install -r requirements.txt
```

---

## 3. Workflow & Usage

### Step 1: Extract Real ISL Landmarks from Downloaded Kaggle Dataset
To extract 63 normalized landmarks from the `ISL-CSLRT` dataset in your Downloads folder:
```powershell
python extract_kaggle_dataset.py
```
This processes the pre-segmented `Frames_Word_Level` images across the 7 signers and generates:
- `data/kaggle_signer_1.csv`
- `data/kaggle_signer_2.csv`
- ...
- `data/kaggle_signer_7.csv`

### Step 2: (Optional) Collect Additional Personal Samples
To collect your own hand samples on your laptop's webcam:
```powershell
python collect_data.py --name your_name --samples 80
```
- Press **C** to start/stop (with a 3-second countdown).
- Press **N / P** to navigate between signs.
- Press **Q** to save and quit.

### Step 3: Train & Compare Models
```powershell
python train_model.py --data-dir data --out model/isl_model.pkl
```
- Trains both **Random Forest** (300 trees) and **MLP Classifier** (128, 64).
- Applies Gaussian jitter data augmentation ($\sigma=0.01$).
- Runs **Leave-One-Person-Out (LOPO)** cross-validation across all signers.
- Refits winning model and saves `model/isl_model.pkl`, `model/report.txt`, and `model/confusion_matrix.png`.

### Step 4: Run Live Real-Time Translation Demo
```powershell
python live_translate.py --model model/isl_model.pkl
```
- **Controls:**
  - `Q` or `Esc`: Exit
  - `C`: Clear sentence buffer
  - `Backspace`: Delete last accepted word
  - `Space` or `S`: Speak entire sentence aloud
  - Pass `--no-speech` if running in an environment without audio output.

### Automated Testing (CI / Verification)
```powershell
pytest tests/test_pipeline.py -v
```

---

## 4. Academic Dataset Citation

This project incorporates ground-truth hand poses from the official **ISL-CSLRT** corpus:
> *ISL-CSLRT: Indian Sign Language Dataset for Continuous Sign Language Recognition and Translation*, Navajeevan Residential School for the Deaf (Andhra Pradesh) & SASTRA Deemed University (Tamil Nadu).

---

## 5. Viva / Presentation Q&A Cheat Sheet

1. **Why MediaPipe landmarks instead of raw CNN pixels?**
   - Direct RGB image CNNs overfit heavily to background clutter, room lighting, skin tone, and clothing.
   - Landmarks strip out background noise, reducing 1080p images to a clean 63-dimensional coordinate space that trains in seconds and executes at 30+ FPS on a CPU.
2. **Why Random Forest / MLP over deep networks?**
   - On normalized geometric coordinates (63 features), Random Forest excels at decision boundaries without heavy compute overhead.
3. **What is Leave-One-Person-Out (LOPO) cross-validation?**
   - Standard random splits over-report accuracy because sequential frames from the same person are near-duplicates. LOPO trains on $N-1$ signers and tests exclusively on a signer never seen during training, proving true anatomical generalizability.
