<!-- Hero Section -->
<div align="center">

![Typing SVG](https://typingsvg.vercel.app/api/svg?width=1000&pause=1500&backgroundOpacity=0&border=false&lines=%5B%7B%22text%22%3A%22Medicine+Alternative+Recommender%22%2C%22color%22%3A%22%230091ff%22%2C%22fontSize%22%3A40%2C%22typingSpeed%22%3A0.02%2C%22deleteSpeed%22%3A0.02%2C%22fontWeight%22%3A%22bold%22%2C%22lineHeight%22%3A1.5%7D%2C%7B%22text%22%3A%22SBERT-based+similarity+search%22%2C%22color%22%3A%22%230091ff%22%2C%22fontSize%22%3A38%2C%22typingSpeed%22%3A0.02%2C%22deleteSpeed%22%3A0.02%7D%2C%7B%22text%22%3A%22Flask+REST+API+%2B+Chip+UI%22%2C%22color%22%3A%22%230091ff%22%2C%22fontSize%22%3A38%2C%22typingSpeed%22%3A0.02%2C%22deleteSpeed%22%3A0.02%7D%5D)

<p style="font-size: 1.1rem; opacity: 0.9; max-width: 650px;">
A lightweight system that recommends safe medicine alternatives using SBERT embeddings, cosine similarity, and a hybrid clinical filter.
</p>

<!-- Tech Badges -->
<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/SBERT-FF4B4B?style=for-the-badge&logo=semanticweb&logoColor=white" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" />
  <img src="https://img.shields.io/badge/ML-Navy?style=for-the-badge&logo=scikitlearn&logoColor=white" />
</p>

</div>

---

## ✨ Overview
A machine learning-powered system to find **equivalent medicine alternatives** using:

- Sentence-BERT embeddings
- Cosine similarity
- Hybrid clinical filtering

Ideal for **medical assistants**, **patient safety tools**, and **pharmacy recommendation systems**.

<img src="./assets/dividers/wave-red.svg" width="100%" />

---

## 🧩 Features

<div align="center">

| 🤖 SBERT Search | ⚡ Real-time UI | 🧪 Hybrid Clinical Filter |
|:--------------:|:----------------:|:-------------------------:|
| Semantic similarity search | Chip-based search suggestions | Active ingredients + indication matching |

</div>

---

## 📁 Project Structure

```bash
medicine-alternative-recommender/
├── app.py                # Flask backend
├── train_model.py        # Builds SBERT embeddings
├── model.py              # Similarity logic
├── templates/
│   └── index.html        # UI
├── static/
│   ├── app.js
│   ├── style.css
│   └── images/
│       └── bg_medical.jpg
├── data/
│   ├── medicines.csv
│   ├── medicine_data.json
│   └── embeddings.npy
└── README.md

```

## 📦 Installation

### 1️⃣ Clone or Download the Project
```
git clone https://github.com/happiestasd/medicine-alternative-recommender.git 
```

### 🧰 2️⃣ Install Requirements

Make sure you have Python 3.8+ installed.

Install dependencies:

```bash 
pip install -r requirements.txt
```
If torch fails on some systems, install manually:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
### 🏗️ 3️⃣ Build Embeddings

Before running the server, generate embeddings for your dataset.
```
python train_model.py
```
This will:

- Load your dataset

- Convert each medicine into SBERT embeddings

- Save the embeddings as `embeddings.npy`

- Save metadata as `medicine_data.json`

### ▶️ Run the Flask Server

``` 
python app.py
```
If successful, you will see:
```
 * Running on http://127.0.0.1:5000/
 ```
Open that URL in your browser.

### 🗂️ Project Structure
```

├── app.py                # Flask backend
├── train_model.py        # Builds SBERT embeddings
├── model.py              # Utility functions for search
├── static/
│   ├── app.js
│   ├── style.css
│   └── images/
│       └── bg_medical.jpg
├── templates/
│   └── index.html        # UI page
├── data/
│   ├── medicines.csv     # Dataset (editable)
│   ├── medicine_data.json
│   └── embeddings.npy
└── README.md
```

🎯 Demo Preview
<div style="display:flex; gap:10px; flex-wrap:wrap;"> <img src="assets\Scrnt.jpg" width="400"/> </div>

### 📜 License

MIT License