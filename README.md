# CodeAlpha_SpeechEmotionRecognitionModel

This repository contains a Deep Learning project that classifies human emotion from audio files. By extracting acoustic features from speech recordings, the model can identify the underlying emotion and gender of the speaker across 14 distinct categories.

🧠 Project Overview

Detecting emotion from audio is a complex sequence-processing task. This project uses **Librosa** to extract audio features (such as MFCCs) and feeds them into a **1D Convolutional Neural Network (Conv1D)** built with TensorFlow/Keras.

The model was trained to predict 14 distinct classes encompassing various emotions split across male and female voices (e.g., `male_angry`, `male_happy`, `male_sad`, `male_neutral`, etc.).

⚙️ Technical Stack

Language: Python
Audio Processing: Librosa, IPython.display
Deep Learning: TensorFlow / Keras
Data Manipulation: Pandas, NumPy
Machine Learning & Metrics: Scikit-learn (Classification Reports, Confusion Matrices)
Visualization: Matplotlib

🏗️ Model Architecture

The model relies on a one-dimensional convolutional approach, which is highly effective for sequential audio feature data.

Input Shape: `(216, 1)`
Core Layers: `Conv1D` (256 filters, kernel size 8) for spatial feature extraction.
Output Layer: `Dense` layer with `14` units and a `softmax` activation function to output probabilities for the 14 emotion classes.

To ensure portability, the model is saved in two parts:

1. `model_json_SER.json`: The structural architecture of the neural network.
2. `Emotions_recognition_model.h5`: The trained weights.

📁 Repository Structure

```text
├── models/
│   ├── model_json_SER.json             # Keras model architecture
│   └── Emotions_recognition_model.h5   # Trained model weights
├── notebooks/
│   └── speechemo.ipynb                 # EDA, feature extraction, and training loop
├── requirements.txt                    # Project dependencies
└── README.md                           # Documentation

```

🚀 Installation & Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/speech-emotion-recognition.git
cd speech-emotion-recognition

```


2. Create a virtual environment (Recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

```


3. Install dependencies:
```bash
pip install -r requirements.txt

```


(Ensure you have `librosa`, `tensorflow`, `pandas`, `numpy`, `scikit-learn`, and `matplotlib` in your requirements file).

💻 Usage: Loading the Model

Because the architecture and weights are separated, you must load the JSON file to reconstruct the model before applying the H5 weights. Inference is provided in the inference.py

