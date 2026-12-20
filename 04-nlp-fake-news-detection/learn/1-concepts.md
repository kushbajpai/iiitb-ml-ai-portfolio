# Text representation and semantic NLP, from scratch to advanced

This guide follows the path text takes on its way to a classifier: cleaning it (lexical processing), counting words (bag of words, TF-IDF), capturing meaning (WordNet, distributional semantics, Word2Vec, GloVe), turning documents into vectors, and classifying them. It ends with topic modelling and the move to transformers. [2-project-walkthrough.md](2-project-walkthrough.md) applies it to fake-news detection.

Contents
1. [Why text is hard for machines](#1-why-text-is-hard-for-machines)
2. [Lexical processing: tokens, stop words, stems and lemmas](#2-lexical-processing-tokens-stop-words-stems-and-lemmas)
3. [Regular expressions for cleaning](#3-regular-expressions-for-cleaning)
4. [Bag of words and n-grams](#4-bag-of-words-and-n-grams)
5. [TF-IDF](#5-tf-idf)
6. [The limits of counting](#6-the-limits-of-counting)
7. [Meaning from knowledge: WordNet and word senses](#7-meaning-from-knowledge-wordnet-and-word-senses)
8. [Meaning from context: distributional semantics](#8-meaning-from-context-distributional-semantics)
9. [Word2Vec: CBOW, skip-gram and negative sampling](#9-word2vec-cbow-skip-gram-and-negative-sampling)
10. [GloVe, fastText and pre-trained embeddings](#10-glove-fasttext-and-pre-trained-embeddings)
11. [From word vectors to document vectors](#11-from-word-vectors-to-document-vectors)
12. [Classifiers for text](#12-classifiers-for-text)
13. [Topic modelling: LDA and NMF](#13-topic-modelling-lda-and-nmf)
14. [Contextual embeddings and transformers](#14-contextual-embeddings-and-transformers)

---

## 1. Why text is hard for machines

Models need numbers, but text is:

- **Unstructured and variable-length.** A headline and an essay are both "one example".
- **Sparse.** English has hundreds of thousands of words, and any one document uses a tiny fraction of them.
- **Ambiguous.** "Bank" (river or money), "Apple" (fruit or company).
- **Full of synonyms.** "Car" and "automobile" mean the same thing but share no letters.

NLP is usually described in three layers:

| Layer | Question | Techniques |
| --- | --- | --- |
| Lexical | What are the words? | tokenising, stemming, lemmatising, BoW, TF-IDF |
| Syntactic | How are the words arranged? | POS tagging, parsing, NER (see [project 06](../../06-syntactic-processing/learn/1-concepts.md)) |
| Semantic | What does it mean? | WordNet, word embeddings, topic models, transformers |

This project uses all three: lexical cleaning, syntactic POS filtering, and semantic Word2Vec features.

## 2. Lexical processing: tokens, stop words, stems and lemmas

- **Tokenisation** splits text into units. Word tokenisers handle punctuation and contractions ("don't" → "do", "n't"). Sentence tokenisers split on sentence boundaries. Modern models use **subword** tokenisers (BPE, WordPiece) that break rare words into common pieces, so there's no "unknown word" problem.
- **Normalisation:** lower-casing, and removing punctuation, numbers, URLs and HTML. What to remove depends on the task. Numbers might matter for financial news.
- **Stop words** are very frequent function words (the, is, of) that carry little topic meaning. Removing them shrinks the vocabulary. Keep them when word order or negation matters: "not good" loses its meaning without "not".
- **Stemming** chops suffixes with rules (Porter, Snowball): "running", "runs" → "run", but also "university" → "univers". It's fast, crude, and doesn't always produce real words.
- **Lemmatisation** maps a word to its dictionary form (lemma) using vocabulary and part of speech: "better" → "good", "mice" → "mouse", "was" → "be". It's slower but accurate, and it needs the POS tag, which is why spaCy runs a tagger first.

There's also **Zipf's law**: a word's frequency is roughly inversely proportional to its rank. A handful of words make up most of any text, and most words are rare. This is why stop-word removal and frequency weighting matter.

## 3. Regular expressions for cleaning

Regex patterns do most text cleaning. The ones used in the project:

| Pattern | Matches |
| --- | --- |
| `\[.*?\]` | anything in square brackets, non-greedy |
| `\w*\d\w*` | any word containing a digit ("2016", "covid19") |
| `[^\w\s]` | punctuation (anything that isn't a word character or whitespace) |
| `\s+` | runs of whitespace, to collapse into one space |

`str.translate(str.maketrans('', '', string.punctuation))` is a faster way to strip ASCII punctuation than regex.

## 4. Bag of words and n-grams

The simplest numeric representation is a **bag of words (BoW)**. Build a vocabulary of all words, then represent each document as a vector of word counts (or 0/1 presence). Word order is thrown away.

```
Doc 1: "fake news spreads fast"     →  fake:1 news:1 spreads:1 fast:1 real:0
Doc 2: "real news spreads slowly"   →  fake:0 news:1 spreads:1 fast:0 real:1 …
```

**n-grams** keep some local order by counting word pairs (bigrams) or triples (trigrams): "white house" or "prime minister" as single features. The vocabulary grows quickly, so n-grams are usually limited to 2 or 3. In scikit-learn, `CountVectorizer(ngram_range=(1, 2))` does both, and that's how the project found its top n-grams per class.

## 5. TF-IDF

Raw counts over-reward words that are common everywhere. **TF-IDF** weighs a word by how characteristic it is of a document:

```
TF(t, d)  = count of term t in document d (often normalised by document length)
IDF(t)    = log( N / df(t) )        N = number of documents, df = documents containing t
TF-IDF    = TF × IDF
```

A word that appears in every document gets IDF ≈ 0 and is effectively ignored. A word frequent in *this* document but rare overall gets a high weight. TF-IDF with a linear classifier is still a strong, fast baseline for text classification and should always be tried.

## 6. The limits of counting

BoW and TF-IDF vectors are:

- **Huge and sparse**: one dimension per vocabulary word, almost all zeros.
- **Blind to meaning**: "car" and "automobile" are orthogonal (similarity 0), and "good" is as far from "great" as it is from "terrible".
- **Blind to order** beyond short n-grams.

Semantic processing tries to put words with similar meanings **close together in a space** where distance means something.

## 7. Meaning from knowledge: WordNet and word senses

One route is to use a hand-built knowledge base:

- **WordNet** is a lexical database that groups words into **synsets** (sets of synonyms, one per meaning) linked by relations: **hypernyms** (dog → canine → mammal: "is a kind of"), hyponyms (the reverse), meronyms ("is a part of"), and antonyms.
- **ConceptNet** and other **knowledge graphs** store general facts as (entity, relation, entity) triples.
- **Word sense disambiguation:** "bank" has several synsets. The **Lesk algorithm** picks the sense whose dictionary definition overlaps most with the words around it.

Knowledge bases are precise but expensive to build, incomplete, and slow to keep up with new words and usage.

## 8. Meaning from context: distributional semantics

The alternative idea, from J.R. Firth (1957): **"You shall know a word by the company it keeps."** Words that appear in similar contexts have similar meanings.

- Build a **co-occurrence matrix**: how often each word appears near each other word (within a window of, say, ±2 words).
- Each row is then a vector for a word. Words used in similar contexts ("coffee" and "tea": "a cup of ___", "hot ___") get similar rows.
- These vectors are huge, so reduce them with **SVD** (as in latent semantic analysis) to a few hundred dense dimensions.

**Cosine similarity** measures how alike two vectors are by the angle between them, ignoring length:

```
cos(A, B) = (A · B) / (‖A‖ ‖B‖)
```

Close to 1 means similar contexts (often synonyms or related words), close to 0 means unrelated, and negative means opposite directions. Note that antonyms often score *high*, because "hot" and "cold" appear in very similar contexts.

## 9. Word2Vec: CBOW, skip-gram and negative sampling

**Word2Vec** (Mikolov et al., 2013) learns dense vectors directly, with a shallow neural network trained on a fake task:

- **CBOW (continuous bag of words):** predict the centre word from its surrounding words. Fast, and good for frequent words.
- **Skip-gram:** predict the surrounding words from the centre word. Slower, and better for rare words and small corpora.

The network has one hidden layer with no activation. Input is a one-hot word (V dimensions), the hidden layer has N neurons (for example 300), and the output is a softmax over the V-word vocabulary. After training, the prediction task is thrown away, and **the input-to-hidden weight matrix (V × N) is the embedding table**: row i is the vector for word i.

A softmax over 3 million words for every training pair is far too slow, so **negative sampling** reframes the task as binary classification. "Do these two words appear together?" Real (word, context) pairs are positives, and a few random words per pair are negatives. Only a handful of weights are updated per step.

The result is vectors whose directions encode meaning, giving the famous **analogies**:

```
vector("king") − vector("man") + vector("woman") ≈ vector("queen")
vector("Paris") − vector("France") + vector("Italy") ≈ vector("Rome")
```

Important training settings in gensim: `vector_size` (dimensions), `window` (context size), `min_count` (ignore rare words), `sg` (0 = CBOW, 1 = skip-gram), `negative` (number of negative samples).

## 10. GloVe, fastText and pre-trained embeddings

- **GloVe** (Stanford, 2014) factorises a global word co-occurrence matrix, combining the counting approach (section 8) with Word2Vec-style training. Pre-trained sets come in 50, 100, 200 and 300 dimensions.
- **fastText** (Facebook, 2016) represents a word as the sum of its **character n-grams** ("where" → "<wh", "whe", "her", …). It can build vectors for words it has never seen, and it handles typos and morphology well.
- **Pre-trained vectors** save you training on billions of words. The project used `word2vec-google-news-300`: about **3 million words and phrases, 300 dimensions**, trained on about 100 billion words of Google News. The trade-off is that the vectors reflect the training corpus's vocabulary, time period and biases.

**Static embeddings have one known limitation:** each word gets exactly *one* vector, so "bank" has the same vector in "river bank" and "bank loan". Section 14 fixes this.

## 11. From word vectors to document vectors

A classifier needs one fixed-length vector per document. Options, from simple to sophisticated:

1. **Average the word vectors** (mean pooling): what the project did. It's simple and surprisingly strong, but word order is lost, and frequent unimportant words dilute the signal.
2. **TF-IDF-weighted average:** weight each word's vector by its TF-IDF score, so distinctive words count for more.
3. **Doc2Vec:** learn a vector per document during Word2Vec-style training.
4. **Sentence embeddings** from transformer models (Sentence-BERT and similar), which are trained specifically so that similar sentences have similar vectors. This is the modern default, and what powers semantic search and RAG systems.

Words missing from the vocabulary (OOV) are usually skipped, and a document with no known words gets a zero vector.

## 12. Classifiers for text

Once each document is a vector, any classifier works:

- **Naive Bayes** (multinomial or Bernoulli) on counts: a very fast, strong baseline for spam and sentiment.
- **Logistic regression:** a linear model with a sigmoid output that learns a weight per feature. Well suited to dense embeddings and to TF-IDF. Use `max_iter` high enough for it to converge.
- **Decision tree:** learns if-then splits on individual dimensions. It overfits easily on 300 dense, uninterpretable dimensions.
- **Random forest:** many trees on bootstrapped samples with random feature subsets, voting together. More robust than one tree.
- **Gradient boosting (XGBoost, LightGBM):** often the strongest on tabular features.
- **Neural networks:** CNNs or LSTMs over word-vector sequences, or fine-tuned transformers.

Evaluation uses accuracy, precision, recall and F1. For fake news, decide which mistake costs more: flagging true news as fake (a false positive) or letting fake news through (a false negative).

## 13. Topic modelling: LDA and NMF

Classification needs labels. **Topic modelling** finds themes *without* them:

- **LDA (latent Dirichlet allocation)** assumes each document is a mixture of topics, and each topic is a distribution over words. It infers both from word co-occurrence. You choose the number of topics, then read each topic's top words ("election, vote, campaign" → politics).
- **NMF (non-negative matrix factorisation)** factorises the document-term (TF-IDF) matrix into document-topic and topic-word matrices with non-negative values. It often gives cleaner topics on short texts.

For fake news, topic models are useful in EDA, to see which topics each class over-represents.

## 14. Contextual embeddings and transformers

- **ELMo (2018)** produced word vectors from a bidirectional LSTM, so the same word gets different vectors in different sentences.
- **BERT (2018)** uses a transformer encoder pre-trained to fill in masked words. Fine-tuning it with a small classification head beat almost every earlier approach on text classification.
- **Modern practice:** start from a pre-trained transformer (DistilBERT, RoBERTa, DeBERTa), fine-tune on your labelled data, or use sentence embeddings plus a simple classifier. Large language models can also classify zero-shot or few-shot from a prompt.

**A caution specific to fake-news datasets.** Models can pick up on *artefacts* instead of meaning: the source's writing style, a dateline like "WASHINGTON (Reuters)" that only appears in true articles, or topics that differ between the classes because of how the data was collected. A high score may mean the model learned "is this Reuters?" rather than "is this true?". Checking which features drive predictions, and testing on articles from different sources, guards against this.

---

Next: [how these ideas were used in the fake-news project →](2-project-walkthrough.md)
