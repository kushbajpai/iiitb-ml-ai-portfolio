# How semantic NLP was used in the fake-news project

This walks through [fake_news_detection_word2vec.ipynb](../fake_news_detection_word2vec.ipynb), a team project with Lavakumarreddy, and links each step to the concept behind it in [1-concepts.md](1-concepts.md). Numbers come from the notebook's saved outputs.

## The task

Classify news articles as **true (1)** or **fake (0)**, using features that capture *meaning* (Word2Vec embeddings) rather than only keyword counts. It's binary text classification with semantic features (§1, §9).

## Step 1: Load and combine

- `True.csv` (21,417 articles) and `Fake.csv` (23,502), each with title, text, subject and date.
- A `news_label` column was added (1 for true, 0 for fake), the two frames were concatenated, and rows with nulls were dropped.
- **Title and text were joined** into one `news_text` field, since headlines carry strong signals (sensational phrasing, for example). `date` was dropped.

## Step 2: Lexical cleaning

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)                               # bracketed text
    text = text.translate(str.maketrans('', '', string.punctuation))  # punctuation
    text = re.sub(r'\w*\d\w*', '', text)                              # words with digits
    return text
```

This is lower-casing and regex-based normalisation (§2, §3). Dropping words with digits removes years, numbers and things like "covid19". That shrinks the vocabulary, but could lose signal if fake and true articles use numbers differently.

## Step 3: POS-based filtering and lemmatisation with spaCy

```python
def lemmatize_nouns(text):
    doc = nlp(text)
    return ' '.join(t.lemma_ for t in doc
                    if t.pos_ == 'NOUN' and not t.is_stop and not t.is_punct)
```

This one step combines three ideas:

- **POS tagging** (a syntactic step, covered in [project 06](../../06-syntactic-processing/learn/1-concepts.md)) to keep only common nouns. spaCy's coarse `NOUN` tag covers the fine tags NN and NNS. Proper nouns (NNP, tagged `PROPN`) are excluded.
- **Lemmatisation** (§2), so "elections" and "election" become one token.
- **Stop-word removal.**

**Why only nouns?** Nouns carry the *topic* of an article (election, tax, investigation, video) and drop a lot of noise. The trade-off is real, though. Fake news often reveals itself through verbs and adjectives ("shocking", "destroys", "slams") and through tone, which this filter throws away. Excluding proper nouns also drops names and sources, which removes some useful signal but also some spurious shortcuts (§14).

**The runtime problem.** spaCy's full pipeline on 44,000 long articles takes hours on a laptop, so the notebook lemmatised a **random sample of 500 articles** (`df_clean.sample(500)`). That kept the project feasible, but it's the single biggest limit on the results. Using `nlp.pipe(texts, batch_size=…, disable=['ner', 'parser'])` would make the full dataset practical. The sample also had no `random_state`, so re-running the notebook gives a different sample and slightly different numbers.

## Step 4: Split, then EDA on training data only

- **70/30 split** of the 500 samples gives 350 train and 150 validation (`random_state=42`).
- EDA was done on the **training split only**, which avoids letting the validation set influence decisions:
  - character lengths of cleaned vs lemmatised text (lemmatised text is much shorter after the noun filter)
  - **word clouds** of the top 40 words for each class
  - **top unigrams, bigrams and trigrams** for each class with `CountVectorizer(ngram_range=(n, n))` (§4)

This EDA is classic lexical analysis: it shows which topics dominate each class before any semantic modelling.

## Step 5: Semantic features with pre-trained Word2Vec

```python
word2vec_model = api.load("word2vec-google-news-300")   # 3,000,000 words × 300 dims

def extract_vectors(doc, model):
    words = [w for w in simple_preprocess(doc) if w in model.key_to_index]
    if not words:
        return np.zeros(model.vector_size)
    return np.mean([model[w] for w in words], axis=0)
```

- **Pre-trained embeddings** (§10): no training on the small sample. The vectors already encode meaning learned from about 100 billion words of news, which suits this domain.
- **Mean pooling** (§11): each article becomes one 300-dimensional vector, the average of its nouns' vectors. Out-of-vocabulary words are skipped, and an article with none gets a zero vector.
- The result is a dense 350 × 300 training matrix: 300 features instead of a sparse vocabulary of thousands.

## Step 6: Classifiers and results

Three classifiers were trained on the vectors (§12).

| Model (validation, 150 articles) | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | **0.86** | 0.863 | 0.851 | **0.857** |

Per class, the logistic regression was balanced: fake news precision 0.86 / recall 0.87, true news 0.86 / 0.85. It isn't biased towards either class.

**The Decision Tree and Random Forest numbers can't be used.** Their evaluation cells compute metrics from `y_val_pred` (the logistic-regression predictions) instead of `y_val_pred_dt` and `y_val_pred_rf`, so they print logistic regression's scores again. The notebook's conclusion that Random Forest performed best isn't supported. The README already flags this.

What we can say: on 300-dimensional averaged embeddings, logistic regression is a natural fit. The features are dense and roughly linearly separable for topic-level differences, and with only 350 training rows, a single decision tree would very likely overfit. Fixing the two cells and re-running would settle the comparison.

## What this project shows

1. **The full NLP pipeline in one notebook:** lexical cleaning → syntactic POS filtering → semantic embeddings → classical ML.
2. **Pre-trained embeddings let small data go far.** 350 training articles reached 86% because the meaning was learned elsewhere.
3. **Engineering constraints shape results.** The 500-article sample was a runtime decision, and it caps how much the model can learn and how reliable the validation estimate is: with 150 examples, ±3 percentage points is within noise.
4. **Re-read your evaluation code.** A copy-pasted variable name silently made two models look identical.

## If I rebuilt it today

1. **Use all 44,000 articles** with `nlp.pipe` and unneeded pipeline components disabled, or skip spaCy lemmatisation for the embedding route entirely (Word2Vec has vectors for inflected forms).
2. **Fix the evaluation cells** and compare all three models properly, adding a **TF-IDF + logistic regression baseline** (§5), which is often very strong on this dataset.
3. **Keep verbs and adjectives, and try TF-IDF-weighted averaging** (§11) so emotionally loaded words count.
4. **Try sentence embeddings or a fine-tuned DistilBERT** (§14) to capture tone and context.
5. **Check for shortcuts.** Look at which words drive predictions, remove source markers (datelines, outlet names), and test on articles from other sources, to make sure the model judges content rather than publisher style.
6. **Set `random_state` on the sample** so the results can be reproduced.

---

← [Concepts](1-concepts.md) · [Cheat sheet and self-check →](3-cheatsheet-and-questions.md)
