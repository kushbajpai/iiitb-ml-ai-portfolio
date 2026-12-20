# Semantic NLP: cheat sheet and self-check

## Formulas and definitions

| Idea | Formula or definition |
| --- | --- |
| TF | count(t, d), often ÷ number of words in d |
| IDF | log(N / df(t)) |
| TF-IDF | TF × IDF |
| Cosine similarity | A·B / (‖A‖‖B‖) |
| Document vector (mean pooling) | (1/k) Σ v(wᵢ) over the k in-vocabulary words |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2PR / (P + R) |

## Stemming vs lemmatisation

| | Stemming | Lemmatisation |
| --- | --- | --- |
| Method | suffix-chopping rules | dictionary lookup plus POS |
| "studies" | "studi" | "study" |
| "better" | "better" | "good" (as an adjective) |
| Speed | fast | slower |
| Output | not always a real word | always a real word |

## Representations compared

| Representation | Dimensions | Captures meaning? | Captures order? | Out-of-vocabulary words |
| --- | --- | --- | --- | --- |
| Bag of words | vocabulary size, sparse | no | no | ignored |
| TF-IDF | vocabulary size, sparse | no (weights importance) | no | ignored |
| Word2Vec / GloVe average | 100–300, dense | yes, one sense per word | no | skipped |
| fastText | 100–300, dense | yes | no | built from character n-grams |
| BERT / sentence transformers | 384–1,024, dense | yes, depends on context | yes | subword tokens |

## Code snippets

```python
# TF-IDF baseline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                    LogisticRegression(max_iter=1000))
clf.fit(X_train_text, y_train)

# Fast spaCy lemmatisation over many documents
lemmas = [" ".join(t.lemma_ for t in doc if t.is_alpha and not t.is_stop)
          for doc in nlp.pipe(texts, batch_size=256, disable=["ner", "parser"])]

# Training your own Word2Vec
from gensim.models import Word2Vec
w2v = Word2Vec(sentences=tokenised_docs, vector_size=100, window=5, min_count=2, sg=1)
w2v.wv.most_similar("election")
w2v.wv.most_similar(positive=["king", "woman"], negative=["man"])

# Sentence embeddings (modern default)
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("all-MiniLM-L6-v2").encode(texts)
```

## Self-check questions

<details><summary>1. Why can BoW say "car" and "automobile" are unrelated?</summary>

Each word is its own dimension, so two different words always have orthogonal one-hot vectors (cosine similarity 0), whatever they mean.
</details>

<details><summary>2. What does IDF do to a word like "said" that appears in nearly every article?</summary>

df ≈ N, so log(N/df) ≈ 0. The word gets almost no weight, however often it appears.
</details>

<details><summary>3. State the distributional hypothesis.</summary>

Words that occur in similar contexts tend to have similar meanings: "you shall know a word by the company it keeps".
</details>

<details><summary>4. CBOW or skip-gram: which predicts what?</summary>

CBOW predicts the centre word from its context. Skip-gram predicts the context words from the centre word. Skip-gram is better for rare words, CBOW is faster.
</details>

<details><summary>5. After training Word2Vec, where are the word vectors?</summary>

In the input-to-hidden weight matrix. Each row corresponds to one vocabulary word. The output layer and the prediction task are discarded.
</details>

<details><summary>6. Why is negative sampling needed?</summary>

A full softmax over millions of words for every training pair is far too expensive. Negative sampling turns it into a few binary "real pair or random pair?" decisions, so only a few weights change per step.
</details>

<details><summary>7. Why might "hot" and "cold" have high cosine similarity?</summary>

They appear in nearly identical contexts ("the water is ___"). Distributional similarity captures relatedness, not synonymy.
</details>

<details><summary>8. What information does mean pooling throw away?</summary>

Word order, and which words are more important. Every word counts equally, and "dog bites man" gets the same vector as "man bites dog".
</details>

<details><summary>9. Why did the project lemmatise only 500 articles, and what's the impact?</summary>

Running spaCy's full pipeline on 44,000 articles row by row is very slow. With 350 training and 150 validation examples, the model sees little data, and the validation estimate is noisy (roughly ±3 points). Batched `nlp.pipe` with unused components disabled would allow the full dataset.
</details>

<details><summary>10. Why are the Decision Tree and Random Forest scores in the notebook identical to Logistic Regression's?</summary>

Their evaluation cells compute metrics from `y_val_pred` (the logistic-regression predictions) instead of their own `y_val_pred_dt` and `y_val_pred_rf`.
</details>

<details><summary>11. What's the main weakness of static embeddings, and what fixed it?</summary>

One vector per word regardless of sense ("bank" in a river and in finance). Contextual models (ELMo, then BERT and other transformers) produce a different vector for each occurrence, depending on the surrounding sentence.
</details>

<details><summary>12. Why could a fake-news classifier score highly without understanding truth?</summary>

It can learn shortcuts from how the dataset was collected: publisher style, datelines, or topic differences between the two sources. Testing on other sources and inspecting important features helps reveal this.
</details>

## Where this sits in the programme

- **Course:** Natural Language Processing. Lexical processing (tokenising, stop words, stemming, lemmatising, BoW, TF-IDF, spell correction, spam detector), Semantic Processing I and II (WordNet, Lesk, distributional semantics, Word2Vec, LDA, NMF), and the semantic classification assignment (this project).
- **Live sessions:** word embeddings (conceptual) and semantic processing demo (training Word2Vec with gensim, GloVe vectors, analogies).

## Further reading

- Jurafsky and Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), chapters on vector semantics and embeddings. Free draft online.
- Mikolov et al., [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) (Word2Vec).
- Jay Alammar, [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) and [The Illustrated BERT](https://jalammar.github.io/illustrated-bert/)
- [gensim Word2Vec tutorial](https://radimrehurek.com/gensim/auto_examples/tutorials/run_word2vec.html) and [Stanford GloVe](https://nlp.stanford.edu/projects/glove/)

---

← [Project walkthrough](2-project-walkthrough.md) · [Back to project README](../README.md)
