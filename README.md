# 😊 Emoji-Based Mood Analyzer

> An end-to-end NLP project that detects human emotion from text using emoji signals + machine learning.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-GoEmotions-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## 📌 What It Does

- **Mood Detection** — Classifies any text into 6 Ekman emotions: Joy, Sadness, Anger, Fear, Surprise, Disgust
- **Sarcasm Detection** — Detects irony using a hybrid rule-based + ML approach
- **Emoji Battle** — Interactive 6-round game where you pick emojis and the AI gives instant verdicts
- **Batch Analyzer** — Upload a CSV, analyze every row, download results
- **Mood Trends** — Tracks your session mood history with charts and well-being alerts

---

## 🖥️ App Preview

| Tab | Feature |
|-----|---------|
| 🔍 Analyze | Live mood + sarcasm detection with emoji breakdown |
| 📈 My Mood Trends | Session timeline, confidence chart, mood donut |
| ⚔️ Emoji Battle | 6-round interactive emoji vs AI game |
| 📂 Batch Analyze | Upload CSV → download mood predictions |

---

## 🗂️ Project Structure

```
emoji_mood_analyzer/
├── app.py                        # Streamlit web app (all 4 tabs)
├── requirements.txt              # Python dependencies
│
├── model/
│   ├── train.py                  # Feature engineering + 4-model training
│   ├── predict.py                # Inference engine + well-being check
│   ├── sarcasm.py                # Sarcasm/irony detector
│   └── artifacts/
│       ├── model.pkl             # Trained mood classifier
│       └── sarcasm_model.pkl     # Trained sarcasm model
│
├── data/
│   ├── sample_data.csv           # Built-in 240-sample fallback dataset
│   ├── real_data_sample.csv      # GoEmotions 6k balanced sample
│   ├── load_dataset.py           # URL-based GoEmotions downloader
│   └── download_hf.py            # HuggingFace library downloader
│
└── notebook/
    └── analysis.ipynb            # Full EDA + model training walkthrough
```

---

## ⚙️ Tech Stack

| Library | Purpose |
|---------|---------|
| `streamlit` | Interactive web app |
| `scikit-learn` | ML models — LR, SVM, Random Forest, Gradient Boosting |
| `pandas` / `numpy` | Data processing |
| `matplotlib` / `seaborn` | Charts and heatmaps |
| `unicodedata` (built-in) | Emoji → Unicode name conversion |

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/emoji-mood-analyzer.git
cd emoji-mood-analyzer
```

### 2. Install dependencies
```bash
py -m pip install -r requirements.txt
```

### 3. Download the dataset (pick one)
```bash
# Option A — direct download (may be blocked by some ISPs)
py data/load_dataset.py

# Option B — via HuggingFace Python library (recommended)
py -m pip install datasets
py data/download_hf.py
```
> **Note:** If both fail, the script auto-generates a 240-sample fallback. The app still works with 97%+ F1.

### 4. Run the app
```bash
py -m streamlit run app.py
```
Browser opens at `http://localhost:8501` automatically.

### 5. Open the notebook
```bash
py -m jupyter notebook notebook/analysis.ipynb
```

---

## 🧠 How It Works

### Key Innovation — Emoji as Text Tokens
```
😊  →  smiling_face_with_smiling_eyes   (via unicodedata.name)
😡  →  angry_face
🤯  →  exploding_head
```
By converting emojis to their Unicode names, they become real **TF-IDF tokens** the model can learn from — no external emoji library needed.

### Model Pipeline
```
Input text + emojis
       ↓
Emoji → Unicode names
       ↓
TF-IDF (word + bigrams, 5000 features)
       ↓
Gradient Boosting Classifier   ← best of 4 models tested
       ↓
Predicted mood + confidence scores
```

### Model Comparison

| Model | CV F1 (macro) | Test F1 |
|-------|--------------|---------|
| **Gradient Boosting** | **0.966** | **0.979** |
| Random Forest | 0.942 | 0.935 |
| Logistic Regression | 0.912 | 0.853 |
| SVM (RBF) | 0.903 | 0.824 |

---

## 📊 Dataset — GoEmotions (Google)

- **Source:** [google-research-datasets/go_emotions](https://huggingface.co/datasets/google-research-datasets/go_emotions)
- **Original size:** ~58,000 Reddit comments, 27 emotion labels
- **Used:** 6,000 balanced sample remapped to **6 Ekman emotions**

| Ekman Emotion | Mapped GoEmotions Labels |
|--------------|--------------------------|
| Joy | admiration, amusement, excitement, gratitude, joy, love, optimism... |
| Sadness | disappointment, grief, remorse, sadness |
| Anger | anger, annoyance, disapproval |
| Fear | fear, nervousness |
| Surprise | confusion, curiosity, realization, surprise |
| Disgust | disgust, embarrassment |

---

## 🙄 Sarcasm Detector

Runs on every input alongside the mood model using a **blended score (60% ML + 40% rules)**:

- Sarcasm phrases: *"oh great"*, *"yeah right"*, *"totally fine"*, *"how wonderful"*
- Sentiment mismatch: positive words + negative emojis (😊 + 😒)
- CAPS ratio, double `!!`, double `??`
- F1 score: **0.769** on held-out test cases

---

## 🔧 Troubleshooting

| Error | Fix |
|-------|-----|
| `streamlit not recognized` | Use `py -m streamlit run app.py` |
| `ModuleNotFoundError` | Run `py -m pip install -r requirements.txt` |
| `model.pkl not found` | Run `py -c "import sys; sys.path.insert(0,'.'); from model.train import train; train()"` |
| Download FAILED | Use `download_hf.py` or use the 240-sample fallback |
| Port 8501 in use | Run `py -m streamlit run app.py --server.port 8502` |

---

## 🔮 Future Scope

- Fine-tune BERT/RoBERTa on full 58k GoEmotions for higher accuracy
- Real-time Twitter stream mood analysis
- LSTM-based mood forecasting from user history
- Multilingual support — emoji meaning varies by culture
- Deploy on HuggingFace Spaces or Streamlit Cloud

---

## 📚 References

- Demszky et al. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL 2020.
- Ekman, P. (1992). *An argument for basic emotions.* Cognition & Emotion.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.

---

## 👩‍💻 Author

**Monalika** — Data Science Project, 2025

---

*Built with Python · Scikit-learn · Streamlit · GoEmotions (Google Research)*
