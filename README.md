# Visual Waste Category Recognition

An end-to-end Machine Learning and Computer Vision application (PS 5.2) that classifies waste images into six categories—**Cardboard**, **Glass**, **Metal**, **Paper**, **Plastic**, and **Trash**—using **PyTorch** (**MobileNetV2** transfer learning), **OpenCV**, **Matplotlib/Seaborn**, and an interactive **Gradio** dashboard.

---

## Project Objective

- Load and validate the **TrashNet** waste-image dataset organized into six category folders.
- Preprocess images consistently using **OpenCV** (`cv2`) and **PyTorch** (`torchvision.transforms`).
- Train a pretrained **MobileNetV2** model with transfer learning on CPU.
- Evaluate the saved model on a held-out test split and generate a **Confusion Matrix** and **Classification Report**.
- Provide an interactive **Gradio** dashboard connecting dataset inspection, preprocessing visualization, training, evaluation, and live waste image classification.

---

## Technology Stack

- **Language:** Python 3.12
- **Deep Learning:** PyTorch, TorchVision (`MobileNetV2`, `IMAGENET1K_V1`)
- **Image Processing:** OpenCV (`opencv-python`), Pillow
- **Data & Metrics:** NumPy, Pandas, scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Web Interface & Demo:** Gradio

---

## Dataset Information & Preparation

- **Dataset:** TrashNet (`garythung/trashnet`, **MIT License** — see `data/LICENSE_TRASHNET.txt`).
- **Total Images:** `2,527` across 6 categories:
  - `data/cardboard/`: `403`
  - `data/glass/`: `501`
  - `data/metal/`: `410`
  - `data/paper/`: `594`
  - `data/plastic/`: `482`
  - `data/trash/`: `137`
- **Stratified Split (`RANDOM_SEED = 42`):**
  - Training (70%): `1,768` images
  - Validation (15%): `379` images
  - Testing (15%): `380` images

To prepare a custom local copy of TrashNet, place JPG/JPEG/PNG images under:

```text
data/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

---

## Project Structure

```text
.
├── app.py                      # Application entry point launching the Gradio dashboard
├── requirements.txt            # Compatible Python dependencies
├── README.md                   # Setup, training, evaluation, and launch guide
├── data/                       # Organized six-category TrashNet dataset
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
├── models/
│   ├── best_model.pth          # Saved MobileNetV2 best validation checkpoint
│   ├── training_history.json   # Recorded epoch loss & accuracy history
│   └── evaluation_metrics.json # Recorded held-out test metrics
├── src/
│   ├── dataset.py              # Dataset validation, stratified splitting, charts, Dataset class
│   ├── preprocessing.py        # OpenCV RGB loading/resizing & PyTorch normalization/tensors
│   ├── model.py                # MobileNetV2 transfer learning & checkpoint save/load
│   ├── train.py                # Training/validation loops, seeding, loss/accuracy plots
│   ├── evaluate.py             # Test-set evaluation, confusion matrix, classification report
│   └── predict.py              # Single-image inference and 6-class probability scoring
├── dashboard/
│   ├── components.py           # White & green CSS styling and KPI/status card builders
│   └── layout.py               # Sidebar navigation and six integrated Gradio sections
├── outputs/
│   ├── confusion_matrix.png
│   ├── training_loss.png
│   ├── validation_loss.png
│   └── classification_report.txt
└── utils/
    └── config.py               # Paths, constants, image size, and CPU training defaults
```

---

## Installation Instructions

1. **Create and activate the Python virtual environment** (already created at `.venv` if running from this workspace):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **Install dependencies:**

```powershell
pip install -r requirements.txt
```

*(For CPU-only PyTorch on Windows, you can install PyTorch CPU wheels first using `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.)*

---

## Running the Project

### 1. Train the Model (CPU Transfer Learning)

```powershell
# Train or resume MobileNetV2 on CPU (defaults: epochs=10, batch_size=16, lr=0.001, early stopping=3)
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.train --epochs 12 --resume
```

Saves the best checkpoint to `models/best_model.pth`, training history to `models/training_history.json`, and plots to `outputs/training_loss.png` and `outputs/validation_loss.png`.

### 2. Evaluate on the Held-Out Test Dataset

```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```

Evaluates `models/best_model.pth` on the `380` held-out test images and writes `outputs/confusion_matrix.png`, `outputs/classification_report.txt`, and `models/evaluation_metrics.json`.

**Observed Saved Model Results (`models/best_model.pth`, Epoch 5 best validation checkpoint with frozen MobileNetV2 backbone + early stopping):**
- **Best Validation Accuracy:** `85.75%`
- **Test Accuracy (380 images):** `84.47%`
- **Macro Precision:** `84.38%`
- **Macro Recall:** `81.22%`
- **Macro F1-Score:** `82.42%`

### 3. Launch the Gradio Dashboard & Classification Demo

```powershell
.\.venv\Scripts\python.exe app.py
```

Open the local URL shown in the terminal (default `http://127.0.0.1:7860`) to access all five sections:
1. **Dataset Management** — folder inspection, split counts, distribution bar chart, and sample gallery.
2. **Image Preprocessing** — OpenCV RGB/resize (`224x224`) & PyTorch normalization preview.
3. **Model Training** — live epoch-by-epoch MobileNetV2 training and loss/accuracy plots.
4. **Model Evaluation** — test-set metrics, confusion matrix heatmap, and classification report.
5. **Waste Classification** — upload JPG/JPEG/PNG waste images for live six-category prediction and probability scores.
