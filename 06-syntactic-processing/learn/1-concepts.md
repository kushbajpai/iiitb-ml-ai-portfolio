# Syntactic processing and POS tagging, from scratch to advanced

Syntactic processing is about the *structure* of a sentence: what role each word plays and how words relate to each other. This guide goes from parts of speech through a progression of taggers (rules, frequency counts, n-grams, HMMs with Viterbi, feature-based classifiers, CRFs, neural models), then on to parsing and named-entity recognition. [2-project-walkthrough.md](2-project-walkthrough.md) applies it to the two notebooks here.

Contents
1. [Where syntax fits in NLP](#1-where-syntax-fits-in-nlp)
2. [Parts of speech and tag sets](#2-parts-of-speech-and-tag-sets)
3. [Why POS tagging is hard: ambiguity and unknown words](#3-why-pos-tagging-is-hard-ambiguity-and-unknown-words)
4. [Rule-based tagging](#4-rule-based-tagging)
5. [Frequency-based taggers: unigram](#5-frequency-based-taggers-unigram)
6. [N-gram taggers and backoff](#6-n-gram-taggers-and-backoff)
7. [Hidden Markov models](#7-hidden-markov-models)
8. [The Viterbi algorithm](#8-the-viterbi-algorithm)
9. [Feature-based classifier taggers](#9-feature-based-classifier-taggers)
10. [Conditional random fields](#10-conditional-random-fields)
11. [Neural taggers](#11-neural-taggers)
12. [Parsing: constituency and dependency](#12-parsing-constituency-and-dependency)
13. [Named-entity recognition and IOB tags](#13-named-entity-recognition-and-iob-tags)
14. [Where syntax is used, and where it's going](#14-where-syntax-is-used-and-where-its-going)

---

## 1. Where syntax fits in NLP

| Level | Question | Example |
| --- | --- | --- |
| Lexical | What are the words? | tokens, lemmas, word counts |
| **Syntactic** | **How are they arranged, and what role does each play?** | **POS tags, parse trees, entities** |
| Semantic | What does it mean? | embeddings, word senses, topics |

Lexical methods treat a sentence as a bag of words, so "Ram killed Ravan" and "Ravan killed Ram" look identical. Syntax recovers who did what to whom. It's also a building block for other tasks: lemmatisation needs the POS (is "saw" a noun or a verb?), information extraction needs entities and relations, and the fake-news project in [04](../../04-nlp-fake-news-detection/learn/2-project-walkthrough.md) used POS tags to keep only nouns.

## 2. Parts of speech and tag sets

Words fall into **open classes**, which constantly gain new members (nouns, verbs, adjectives, adverbs: "selfie", "to google"), and **closed classes**, which rarely change (determiners, pronouns, prepositions, conjunctions, auxiliaries).

Two tag sets matter in practice:

**Penn Treebank** (fine-grained, 36 tags plus punctuation). Used by NLTK and by spaCy's `tag_`:

| Tag | Meaning | Example |
| --- | --- | --- |
| NN / NNS | noun, singular / plural | desert / deserts |
| NNP / NNPS | proper noun, singular / plural | Delhi / Americans |
| VB | verb, base form | (could) desert |
| VBD / VBG / VBN | past tense / gerund or present participle / past participle | wished / painting / based |
| VBZ / VBP | 3rd-person singular present / other present | loves / love |
| JJ, RB | adjective, adverb | quiet, quickly |
| DT, IN, PRP, MD, CD | determiner, preposition, pronoun, modal, number | the, in, she, could, 1 |

**Universal Dependencies (UPOS)** (coarse, 17 tags, shared across languages). Used by spaCy's `pos_`: NOUN, PROPN, VERB, AUX, ADJ, ADV, ADP, DET, PRON, NUM, PUNCT, SYM and so on. NN and NNS both map to NOUN, and modal "could" is AUX.

## 3. Why POS tagging is hard: ambiguity and unknown words

- **Ambiguity.** Most common English word *types* have more than one possible tag. "She wished she could **desert** him in the **desert**": the first "desert" is a verb and the second a noun. "Book a flight" vs "read a book". "Painting" can be a gerund (VBG) or a noun.
- **Unknown words.** New names, typos and domain terms ("Delhi" in a corpus of 1980s Wall Street Journal text) never appeared in training.
- **Domain shift.** A tagger trained on news does worse on tweets, medical notes or code comments.
- **Capitalisation and tokenisation quirks** change tags: "UpGrad" vs "upGrad", "start-up" split into three tokens.

The two key information sources are the **word itself** (some tags are far more likely for some words) and its **context** (a word after "the" is probably a noun or adjective). Every tagger below is a different way of combining the two.

## 4. Rule-based tagging

The oldest approach is hand-written rules: "a word ending in -ing after a form of *be* is VBG", "a word after a determiner is not a verb". Modern variants **post-correct** a statistical tagger with rules for known domain cases.

- Pros: transparent, needs no training data, and easy to patch for one domain.
- Cons: brittle, labour-intensive, and rules interact in surprising ways. They need careful testing: a rule that fixes one sentence can break others.
- **Brill's transformation-based tagger** combined the two ideas: start from the most frequent tag, then *learn* an ordered list of correction rules from data.

## 5. Frequency-based taggers: unigram

The simplest learned tagger gives each word **the tag it had most often in training**:

```
tag(w) = argmax_t  count(w, t)
```

If "painting" appeared 32 times as NN and 8 times as VBG in training, it's always tagged NN. That's surprisingly strong (around 88–90% accuracy on news text), because most words are usually used one way. But it ignores context entirely ("desert" always gets the same tag), and it has **no answer for unseen words**: NLTK's `UnigramTagger` returns `None`.

## 6. N-gram taggers and backoff

Add context by conditioning on the previous tags:

- **Bigram tagger:** the most likely tag given the word *and the previous tag*.
- **Trigram tagger:** given the word and the previous *two* tags.

More context helps with ambiguity, but **sparsity** grows fast. Most (word, previous-tag, previous-tag) combinations never occur in training, so a trigram tagger on its own often has no answer.

**Backoff** chains taggers: try the trigram, and if it has no answer, try the bigram, then the unigram, then a **default** (for example NN, the most common tag for unknown words) or a **regex tagger** ("-ed → VBD", "-ly → RB", capitalised → NNP, digits → CD). Without that final fallback, unknown words still get `None`.

These n-gram taggers make **greedy, local** decisions: each word's tag is fixed before the next is considered, with no way to revise an earlier choice.

## 7. Hidden Markov models

An HMM treats tagging as decoding a hidden sequence:

- **Hidden states** are the tags (we can't see them).
- **Observations** are the words (we can).
- Two sets of probabilities are learned by counting in a tagged corpus:
  - **Transition** P(tagᵢ | tagᵢ₋₁): how likely one tag is to follow another (DT → NN is common, DT → VB is rare).
  - **Emission** P(wordᵢ | tagᵢ): how likely a tag is to produce a word (P("desert" | NN) vs P("desert" | VB)).

The best tag sequence maximises the product over the whole sentence:

```
argmax_{t1…tn}  Π P(tᵢ | tᵢ₋₁) · P(wᵢ | tᵢ)
```

Unlike greedy n-gram taggers, the HMM scores **whole sequences**, so a later word can change the best tag for an earlier one. Its two "Markov" assumptions are that each tag depends only on the previous tag, and each word depends only on its own tag. It's a **generative** model: it models how tags produce words.

## 8. The Viterbi algorithm

With 36 tags and a 20-word sentence there are 36²⁰ possible sequences, far too many to score one by one. **Viterbi** uses dynamic programming. For each position and each tag, it keeps only the **best-scoring path that ends in that tag**:

```
V[i][t] = max over t'  ( V[i−1][t'] · P(t | t') ) · P(wᵢ | t)
```

and stores a back-pointer to the t' that achieved the max. At the end, take the best final tag and follow the back-pointers. The cost is O(n · T²) instead of Tⁿ.

**Unknown words** have zero emission probability for every tag, which zeroes out every path. Fixes include smoothing, using suffix-based emission estimates, or backing off to rules.

## 9. Feature-based classifier taggers

Instead of counting, treat each word as a **classification problem with hand-crafted features**:

- the word itself, lower-cased
- suffixes and prefixes (last 1–3 characters: "-ing", "-ed", "-ly", "-tion")
- shape: capitalised? all caps? contains digits or hyphens?
- the previous and next words
- **the tags already assigned** to the previous one or two words

A classifier (Naive Bayes, maximum entropy / logistic regression, or decision trees) learns from these features. Because features like "capitalised" and "ends in -i" generalise beyond specific words, **unknown words get sensible tags**. NLTK's `ClassifierBasedPOSTagger` works this way, using Naive Bayes by default.

## 10. Conditional random fields

A **CRF** combines the strengths of sections 8 and 9:

- Like a classifier, it uses **rich, overlapping features** of the input.
- Like an HMM, it scores the **whole label sequence** jointly, with learned transition weights between adjacent labels, and is decoded with Viterbi.
- Unlike the HMM, it's **discriminative**: it models P(tags | words) directly, without having to model how words are generated. That's why it can use any feature of the sentence freely.

Linear-chain CRFs were the state of the art for POS tagging and NER for about a decade (via `sklearn-crfsuite` in Python), and they're still a strong choice for small labelled datasets.

## 11. Neural taggers

- **BiLSTM-CRF:** word embeddings (plus character-level embeddings for unknown words) go into a bidirectional LSTM that reads the sentence both ways (see [project 03](../../03-rnn-stock-prices/learn/1-concepts.md#10-stacking-bidirectional-rnns-and-dropout)), with a CRF layer on top for consistent sequences. Strong results with no feature engineering.
- **Transformers:** fine-tuned BERT-style models reach about 97–98% POS accuracy on English news text. Modern spaCy pipelines (`en_core_web_trf`) use one. The small `en_core_web_sm` model uses a compact CNN, which is less accurate but much faster.

Accuracy on the standard Penn Treebank WSJ test set has gone from about 93% (unigram plus rules) to over 97% (HMM, CRF and neural). The remaining errors are hard cases that even human annotators disagree on.

## 12. Parsing: constituency and dependency

POS tags label words, and **parsing** recovers the sentence's structure.

**Constituency parsing** groups words into nested phrases using a grammar (often a context-free grammar):

```
(S (NP upGrad) (VP is (NP a great platform)))
S → NP VP,   VP → V NP,   NP → DT JJ NN
```

Ambiguity is everywhere: "I saw the man with the telescope". Who has the telescope? **Probabilistic CFGs** learn rule probabilities from a treebank, and the **CKY algorithm** finds the most likely parse.

**Dependency parsing** links each word to its **head** with a labelled relation, giving a tree with no phrase nodes:

```
"She deserted him"   →   deserted ← nsubj ← She,   deserted → dobj → him
```

Common relations: `nsubj` (subject), `dobj`/`obj` (object), `amod` (adjective modifier), `prep`/`pobj`, `det`, `aux`. Dependency trees are compact, work across languages, and are the default in spaCy (`token.dep_`, `token.head`). A classic use is detecting **active vs passive voice**: a passive sentence has an `nsubjpass` relation and an `auxpass` auxiliary.

## 13. Named-entity recognition and IOB tags

**NER** finds and classifies spans of text that name real-world things: PERSON, ORG, GPE (countries and cities), DATE, MONEY, PRODUCT, and so on. "Apple is looking at buying a UK-based start-up for $1 billion" → Apple (ORG), UK (GPE), $1 billion (MONEY).

Because entities can span several words, NER is framed as **sequence labelling** with **IOB tags**:

```
Google  Inc   opened  in  Silicon  Valley
B-ORG   I-ORG O       O   B-LOC    I-LOC
```

- **B-** begins an entity, **I-** continues it, and **O** is outside any entity.

The same tagging machinery applies: HMMs, CRFs with word-shape and gazetteer features, and BiLSTM-CRF or transformer models. **Custom NER** trains these on domain labels, for example diseases and treatments in medical text (a classic CRF exercise) or product attributes in e-commerce. Evaluation uses entity-level precision, recall and F1: an entity only counts as correct if its full span *and* type match.

## 14. Where syntax is used, and where it's going

Practical uses:

- **Information extraction:** subject-verb-object triples, relations between entities, filling a knowledge graph.
- **Chatbots and search:** pulling dates, places and product names out of a query ("flights from Delhi to Mumbai next Friday").
- **Text-to-speech:** heteronyms such as "**read**" (present) vs "**read**" (past), or "desert" the noun vs the verb, are pronounced differently, and POS tags decide which.
- **Grammar checking**, and **lemmatisation** for search indexing.
- **Pre-processing for other models**, such as keeping only nouns or extracting noun phrases as keywords.

With large transformer models, explicit syntax is often no longer a *required* step: the models learn much of it internally, and probing studies show that BERT's layers encode POS and dependency information. Syntactic tools are still valuable where speed, transparency or small data matter, and for structured extraction pipelines, which is why spaCy remains a standard production tool.

---

Next: [how these ideas were used in the notebooks →](2-project-walkthrough.md)
