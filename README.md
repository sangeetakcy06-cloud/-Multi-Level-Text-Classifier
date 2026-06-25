# Multi-Label Text Classification using Logistic Regression

An academic project implementing a multi-label text classification system using Logistic Regression with OneVsRest strategy, including detailed analysis of Hypothesis Space and Inductive Bias.

## Project Structure

```
├── src/
│   ├── data_generator.py    # Synthetic academic dataset generator
│   ├── data_loader.py       # Data loading & label distribution analysis
│   ├── preprocessor.py      # Text cleaning, tokenization, lemmatization
│   ├── feature_engineer.py  # BoW & TF-IDF vectorization
│   ├── classifier.py        # OneVsRest LogisticRegression + GridSearchCV
│   ├── evaluator.py         # Multi-label metrics (Hamming, Jaccard, F1)
│   ├── visualizer.py        # All plots (features, metrics, boundaries)
│   └── utils.py             # Path & file utilities
├── data/
│   ├── raw/academic_papers.csv
│   └── processed/preprocessed_data.csv
├── notebooks/
│   └── analysis_dashboard.ipynb
├── docs/
│   └── project_report.md
├── plots/                   # Generated visualizations
├── run_pipeline.py          # End-to-end pipeline runner
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python run_pipeline.py
```

This generates the dataset, trains models, evaluates, and saves plots to `plots/`.

## Labels

- Machine Learning (ML)
- Computer Vision (CV)
- Natural Language Processing (NLP)
- Optimization (OPT)
- Software Engineering (SE)

## Key Concepts Explored

- **Hypothesis Space**: Linear decision boundaries of Logistic Regression in high-dimensional TF-IDF space
- **Inductive Bias**: L1/L2 regularization assumptions, linearity assumption, label independence in OvR
