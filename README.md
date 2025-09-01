🔫 Gun Audio Classification & Prediction
📌 Overview

This project classifies gunshot audio recordings into specific firearm types using deep learning (Keras CNN) and a scikit-learn baseline (RandomForest).
It supports training, evaluation, accuracy/heatmap plots, and prediction on new .wav files or folders.

📂 Dataset Structure

Your dataset is organized like this:

C:\Users\sagni\Downloads\Gun Detection\archive\
│── MP5\
│     ├── *.wav
│── Zastava M92\
│     ├── *.wav
│── M4\
│     ├── *.wav
│── MG-42\
│     ├── *.wav
│── M249\
│     ├── *.wav
│── IMI Desert Eagle\
│     ├── *.wav
│── M16\
│     ├── *.wav
│── AK-12\
│     ├── *.wav
│── AK-47\
│     ├── *.wav


Each folder = one class (firearm type), containing multiple .wav files.

⚙️ Setup

Install dependencies

pip install numpy pandas librosa soundfile scikit-learn joblib pyyaml matplotlib tensorflow


Clone/Save repo locally
Place all scripts (gun_audio_train.py, gun_audio_plots.py, gun_audio_predict_notebook.py) in your project folder.

🏋️ Training

Run training to build both models (CNN + RandomForest baseline):

python gun_audio_train.py


This will:

Train CNN on log-mel spectrograms

Train RandomForest on tabular audio features (MFCC stats + spectral features)

Save artifacts in:

C:\Users\sagni\Downloads\Gun Detection\
│── gun_audio_cnn.h5
│── gun_audio_baseline.pkl
│── gun_audio_config.yaml
│── gun_audio_metrics.json
│── label_mapping.json
│── history.csv
│── sample_predictions.csv

📊 Evaluation & Plots

Run plotting script:

python gun_audio_plots.py


It will generate:

accuracy_curve.png → Training/validation accuracy curve

confusion_matrix_full.csv → Full confusion matrix

confusion_heatmap_top25.png → Heatmap of top 25 most frequent classes

🔮 Prediction
1) Jupyter/Notebook Usage (recommended)

Use the notebook-friendly script:

from gun_audio_predict_notebook import predict_folder_or_file

# Single file
predict_folder_or_file(
    r"C:\Users\sagni\Downloads\Gun Detection\archive\M4\shot_001.wav",
    r"C:\Users\sagni\Downloads\Gun Detection\pred_single.csv",
    topk=3
)

# Whole folder
predict_folder_or_file(
    r"C:\Users\sagni\Downloads\Gun Detection\archive\AK-47",
    r"C:\Users\sagni\Downloads\Gun Detection\pred_ak47.csv",
    topk=5
)

2) Output Format (CSV)

Each row in the predictions CSV contains:

file	pred_keras	pred_keras_conf	pred_sklearn	pred_sklearn_conf	pred_ensemble	pred_ensemble_conf	topK_ensemble_labels	topK_ensemble_scores

pred_keras → CNN prediction

pred_sklearn → RandomForest prediction

pred_ensemble → Average of both (if both models available)

topK_... → Top-k predictions (pipe-separated labels + scores)

📈 Example Results

Sample row from predictions:

file,pred_keras,pred_keras_conf,pred_sklearn,pred_sklearn_conf,pred_ensemble,pred_ensemble_conf,top3_ensemble_labels,top3_ensemble_scores
C:\...\AK-47\shot_001.wav,AK-47,0.92,AK-47,0.88,AK-47,0.90,AK-47|M16|AK-12,0.90|0.05|0.03
![Confusion Matrix Heatmap](accuracy_curve.png)
🌟 Extensions

Add spectrogram visualizations per prediction.

Integrate real-time microphone inference for live gun detection.

Use anomaly detection (autoencoders) for unknown weapons.

⚡ You now have:

Training pipeline → .h5, .pkl models

Evaluation → accuracy + heatmap plots

Prediction script → works in Jupyter & saves CSV
Author
SAGNIK PATRA
