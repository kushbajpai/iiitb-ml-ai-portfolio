# 04 · Fake news detection with Word2Vec

**Notebook:** [fake_news_detection_word2vec.ipynb](fake_news_detection_word2vec.ipynb) · **Report:** [report.pdf](report.pdf) · Team project with **Lavakumarreddy**

**Learn the topic:** [concepts from scratch to advanced](learn/1-concepts.md) · [how it was used in this project](learn/2-project-walkthrough.md) · [cheat sheet and self-check](learn/3-cheatsheet-and-questions.md)

## Problem
The task is to classify news articles as true or fake from their meaning, not just keywords, using semantic word embeddings.

## Data
`True.csv` (21,417 articles) and `Fake.csv` (23,502 articles), each with title, text and date. These are the files from the public [Fake and Real News dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset). They aren't committed here.

## Approach
1. Cleaned the text (lower-casing, removing punctuation and digits), then used spaCy to keep only lemmatised nouns (NN and NNS).
2. Ran EDA on the training split: text lengths, top unigrams, bigrams and trigrams for each class, and word clouds.
3. Built features by averaging pre-trained `word2vec-google-news-300` vectors over each article.
4. Trained Logistic Regression, Decision Tree and Random Forest models.

To keep spaCy's runtime manageable, the notebook works on a random sample of 500 articles, so the validation set has 150.

## Result
| Model (validation, 150 articles) | Accuracy | F1 |
| --- | --- | --- |
| Logistic Regression | **0.86** | **0.857** |

**Note:** the Decision Tree and Random Forest evaluation cells reuse the Logistic Regression predictions (`y_val_pred`) instead of their own (`y_val_pred_dt`, `y_val_pred_rf`). Their printed scores are therefore identical to Logistic Regression's and don't measure those models. The notebook's conclusion that Random Forest is best isn't supported by these numbers.

## What I'd do next
- Fix the two evaluation cells and compare the three models properly.
- Train on the full 44k articles. A faster lemmatiser such as `nlp.pipe` with batching would make that practical.
- Compare with TF-IDF and a fine-tuned transformer baseline.
