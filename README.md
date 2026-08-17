# Comparison Analysis of Word Embedding Techniques in Natural Language Processing (NLP)

An interactive evaluation dashboard and real-time sentiment/topic classification platform for evaluating static word embedding techniques across multiple domain datasets.

---

### Link to the web dashboard: 
https://fyp-word-embeddings-dashboard.streamlit.app/

---

## Project Overview

This project investigates the performance, domain adaptability, and classification capabilities of three popular word embedding models:

- **FastText** (Facebook, 2016)
- **GloVe** (Stanford, 2014)
- **Word2Vec** (Google, 2013)

Each embedding technique is evaluated across five distinct domain datasets, with **2,000 samples per dataset**, paired with three baseline classification algorithms:

1. **Entertainment**: Movie reviews sentiment analysis (Positive, Negative)
2. **Literature**: Poem excerpts emotion classification (Anger, Fear, Joy, Love, Sadness, Surprise)
3. **News**: News authenticity detection (Real, Fake)
4. **Social Media**: Short tweets sentiment polarity (Positive, Negative, Neutral, Irrelevant)
5. **Sports**: News headline topic classification (Archery, Athletics, Badminton, Esports, Swimming)

Evaluated classifiers include:

- **Multinomial Naïve Bayes**
- **Logistic Regression**
- **Random Forest**

---

## System Requirements

- **Python Version**: Python 3.10 or 3.11 (Recommended for compatibility with Scikit-learn pickled models)
- **OS**: Windows, macOS, or Linux

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd "Dashboard v2"
```

### 2. Set Up a Virtual Environment

**Windows (PowerShell):**

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3.10 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Required NLTK Corpora

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

---

## Project Directory Structure

```text
Dashboard v2/
│
├── assets/                  # CSV domain summary files & pipeline diagrams
├── conf_matrix/             # Generated confusion matrix image assets
├── stacked_bar_charts/      # Metric comparison charts across domains
├── word_embedding_model/    # Pre-trained KeyedVectors embedding files (.bin)
│
├── dashboard2.py            # Streamlit multi-page dashboard UI
├── predict.py               # Text preprocessing and real-time inference pipeline
├── requirements.txt         # Project package dependencies
└── README.md                # Project documentation
```

---

## Running the Dashboard

Start the Streamlit local server:

```powershell
streamlit run dashboard2.py
```
