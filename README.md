# 🤖 AI Tech Stack Recommender
### Project 3 — DecodeLabs Industrial Training | Batch 2026

A **content-based filtering recommendation engine** that maps a user's raw skills to the most relevant tech job roles using **TF-IDF vectorization** and **Cosine Similarity**.

---

## 📌 Project Overview

Modern job seekers face "Choice Overload" — hundreds of roles, each requiring a different skill set. This engine solves that by acting as a **Digital Matchmaker**: given 3+ skills, it returns the Top-3 most aligned career paths with a mathematical similarity score.

---

## 🧠 Algorithm Pipeline

```
User Skills Input
      │
      ▼
┌─────────────────────┐
│  Step 1: Ingestion  │  ← Build TF-IDF user profile vector
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Step 2: Scoring    │  ← Cosine Similarity vs all job roles
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Step 3: Sorting    │  ← Rank by similarity score (desc)
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Step 4: Filtering  │  ← Return Top-N results only
└─────────────────────┘
      │
      ▼
  Recommendations
```

---

## 📂 Project Structure

```
AI-Recommendation-System/
├── data/
│   └── raw_skills.csv          # 30 job roles with required skills
├── notebooks/
│   └── recommendation.ipynb    # Main Jupyter notebook (step-by-step)
├── src/
│   ├── recommender.py          # TF-IDF + Cosine Similarity engine
│   └── preprocess.py           # Data loading & cleaning helpers
├── outputs/                    # Saved results & screenshots
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/AI-Recommendation-System.git
cd AI-Recommendation-System
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook notebooks/recommendation.ipynb
```

### 4. Or run the script directly
```bash
python src/recommender.py
```

---

## 💡 Sample Output

```
User Skills: ['Python', 'Machine Learning', 'TensorFlow']

🏆 Top 3 Recommended Job Roles:
 rank              job_role  similarity_score  match_%
    1  Machine Learning Engineer            0.8921   89.2%
    2        AI Research Scientist            0.7634   76.3%
    3      Computer Vision Engineer            0.6812   68.1%
```

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas | Data loading & manipulation |
| Scikit-learn | TF-IDF vectorization & Cosine Similarity |
| NumPy | Vector math |
| Matplotlib | Score visualization |
| Jupyter Notebook | Interactive development |

---

## 📖 Key Concepts

- **Content-Based Filtering** — Recommends based on item attributes, not user history
- **TF-IDF Weighting** — Rewards specific/rare skills, penalizes generic ones
- **Cosine Similarity** — Measures angular alignment between vectors (magnitude-invariant)
- **Cold Start Handling** — Onboarding via explicit skill input (no history needed)

---

## 👨‍💻 Author

Built as part of the **DecodeLabs AI Industrial Training Program — Batch 2026**

---

## 📄 License

MIT License
