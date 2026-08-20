# IMDB Movie Reviews — Sentiment Analysis with NLP

## Overview
A binary text classification project that predicts whether a movie review
expresses **positive** or **negative** sentiment, using classic NLP
techniques and scikit-learn. This project focuses on turning raw text
into model-ready features and comparing algorithms suited for text data.

## Problem Statement
Given the raw text of a movie review, predict whether the sentiment is
positive or negative — a binary classification problem on unstructured
text data.

## Dataset
- 50,000 movie reviews (IMDB Dataset)
- Two columns: `review` (raw text) and `sentiment` (positive/negative)
- Perfectly balanced: 25,000 positive, 25,000 negative reviews
- Source: Kaggle — IMDB Dataset of 50K Movie Reviews

## Data Cleaning
- Removed HTML artifacts (e.g. `<br />` tags) left over from web-scraped
  review text
- Lowercased all text to avoid treating "Good" and "good" as different
  words
- Used BeautifulSoup for robust HTML tag removal

## Target Variable
- Encoded `sentiment` into a binary `labels` column: `positive → 1`,
  `negative → 0`
- Confirmed balanced classes (50/50), so no special imbalance handling
  was required (unlike prior projects)

## Feature Engineering — Text Vectorization
- Raw text can't be fed directly into ML models, so it was converted
  into numeric features using **TF-IDF (Term Frequency – Inverse
  Document Frequency)**
- Limited vocabulary to the top 5,000 most informative words
  (`max_features=5000`)
- Removed common English stop words (e.g. "the", "is", "a") that carry
  no sentiment signal
- Fit the vectorizer only on training data, then applied it to test data,
  to avoid data leakage

## Methodology
- Standard 80/20 train-test split, stratified on the target label
- Trained and compared two models suited for text classification:
  1. **Logistic Regression** — a strong, flexible baseline for
     high-dimensional text data
  2. **Multinomial Naive Bayes** — a classic, fast NLP algorithm that
     assumes word independence

## Results

| Model | Accuracy | Precision (avg) | Recall (avg) | F1-score (avg) |
|---|---|---|---|---|
| Logistic Regression | **0.89** | 0.89 | 0.89 | **0.89** |
| Naive Bayes | 0.85 | 0.85 | 0.85 | 0.85 |

Both models performed well and consistently across both classes, since
the dataset was balanced and genuinely predictive of sentiment — a
contrast to prior projects where class imbalance or weak feature signal
complicated evaluation.

## Key Insight
Logistic Regression outperformed Naive Bayes across every metric.
Naive Bayes assumes each word contributes independently to sentiment,
which breaks down for phrases like "not good," where word order and
combination matter. Logistic Regression captures these relationships
more effectively via TF-IDF weighted features.

## Bonus: Most Influential Words
Extracted model coefficients to identify which words most strongly
signal positive or negative sentiment, adding an interpretability layer
beyond raw accuracy metrics.

## Final Model Choice
**Logistic Regression** was selected as the best model — highest and
most balanced performance across precision, recall, and F1-score for
both classes.

## Tools Used
Python, pandas, scikit-learn (TfidfVectorizer, LogisticRegression,
MultinomialNB), BeautifulSoup

## How to Run
1. Clone this repo
2. `pip install -r requirements.txt`
3. Open `notebook.ipynb` and run all cells in order

## Limitations / Future Work
- TF-IDF treats words independently of order; embedding-based approaches
  (e.g. Word2Vec, or transformer models like BERT) could capture deeper
  context and improve performance further
- Vocabulary was capped at 5,000 words for efficiency; a larger
  vocabulary could be tested for marginal gains