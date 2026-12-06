# 3–5 minute project demo video script

1. **Intro (20 sec):** “This is my DL-02 Plant Leaf Disease Classification project, built with MobileNetV2 transfer learning.”
2. **Problem & data (40 sec):** Explain the PlantVillage dataset source, classes, and why image classification can support an educational crop-health workflow. Show the dataset folder layout; do not expose private data.
3. **Method (60 sec):** Show `src/train.py`: reproducible stratified 70/15/15 split, augmentation, pretrained MobileNetV2 feature extractor, classifier head, validation-based checkpoint selection.
4. **Training evidence (45 sec):** Open `results/learning_curves.png` and `results/confusion_matrix.png`; state only values found in `results/metrics.json`. Explain at least one observed misclassification.
5. **Live demo (60 sec):** Run `streamlit run app.py`, upload a test leaf image, show top-3 predictions. Use an image from the held-out test set, and say its true label.
6. **Limitations & conclusion (30 sec):** Explain dataset/domain shift, limited classes, and that it is not an agricultural diagnosis tool.
7. **Close (10 sec):** Show GitHub repository URL and report.

Recording checklist: screen-record the actual running application; include actual training plots and metrics; upload video to Google Drive; set General access to “Anyone with the link” (Viewer); test the link in a private/incognito window.
