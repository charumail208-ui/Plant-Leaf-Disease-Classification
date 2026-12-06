# Plant Leaf Disease Classification (DL-02)

**Bleep Education Deep Learning Internship — Week 2**  
Domain: Agriculture | Task: Image classification | Model: MobileNetV2 transfer learning

## Problem
Classify leaf photographs into the healthy/disease categories represented in the PlantVillage dataset. This is an educational prototype and is **not** a crop diagnosis or treatment recommendation tool.

## Objectives
- Prepare and split image data reproducibly.
- Train a CNN baseline and a MobileNetV2 transfer-learning model.
- Track training/validation loss and accuracy.
- Evaluate once on a held-out test set using accuracy, precision, recall, F1 and a confusion matrix.
- Inspect mistakes and demonstrate predictions in Streamlit.

## Dataset
PlantVillage (as specified in the assignment PDF): https://www.kaggle.com/datasets/emmarex/plantdisease  
The dataset is not bundled in this repository. Download it from the source and arrange it as described below. Follow the dataset's license/terms and cite it in your report.

Expected input layout (one folder per class):
```
data/plantvillage/
  Tomato___healthy/
    image1.jpg
  Tomato___Early_blight/
    image2.jpg
  ...
```
The training script makes stratified train/validation/test splits (70/15/15) from the image paths, with a fixed seed. Keep near-duplicate images from the same source/group together if group metadata is available.

## Stack
Python, PyTorch, torchvision, scikit-learn, matplotlib, Streamlit, Pillow.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Train and evaluate
```bash
python src/train.py --data_dir data/plantvillage --epochs 8 --batch_size 32
```
For limited hardware, start with `--epochs 2 --batch_size 16`. If CUDA is available, the script uses it automatically. It downloads MobileNetV2 pretrained weights on first run; use an internet connection for that step. The trained checkpoint, plots, and metrics are saved in `results/`.

## Run the demo
```bash
streamlit run app.py
```
Upload a leaf image. The interface shows the predicted dataset class and top-3 probabilities. The confidence is a model score, not a calibrated probability of real-world disease.

## Repository map
- `src/train.py`: dataset split, preprocessing, model, training, test evaluation
- `src/model.py`: MobileNetV2 transfer-learning model and checkpoint helpers
- `app.py`: image upload inference interface
- `tests/test_model.py`: small model/checkpoint sanity test
- `reports/project_report.pdf`: internship report draft
- `presentation.pptx`: presentation slides
- `video_demo_script.md`: narration and recording checklist

## Evaluation evidence to submit
After training, include the actual `results/metrics.json`, learning curves, confusion matrix, sample predictions and screenshots. **Do not report placeholder or unrun metrics as results.** The PDF report currently identifies where real results must be inserted.

## Limitations
PlantVillage images are often clean and controlled. Accuracy may drop on field photos with clutter, lighting changes, different cultivars or unseen disease types. The model only recognizes its trained labels and can be confidently wrong. Use expert confirmation for real crop decisions.

## References
1. PlantVillage dataset: https://www.kaggle.com/datasets/emmarex/plantdisease
2. MobileNetV2: Sandler et al., “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” CVPR 2018.
3. PyTorch: https://pytorch.org/
4. torchvision: https://pytorch.org/vision/stable/
5. Bleep Education, *Internship Project Assignment*, DL-02 and Minimum Deep Learning Evidence; Standard Internship Project Guidelines.
