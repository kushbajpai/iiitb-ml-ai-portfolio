# How POS tagging was used in this folder

These two notebooks are guided exercises from the programme's live sessions on syntactic processing. This walkthrough explains each step, links it to [1-concepts.md](1-concepts.md), and points out one bug and a few details worth noticing.

## Notebook 1: from a pre-trained tagger to a trained classifier

[pos_tagging_ngram_vs_classifier.ipynb](../pos_tagging_ngram_vs_classifier.ipynb) walks through the progression of taggers in the concepts guide, in order: pre-trained, rules on top, frequency-based n-grams, then a learned classifier. The notebook's own summary describes the same ladder:

1. Pre-trained models
2. Pre-trained models plus manual rule-based adjustments
3. Custom-trained models with frequency logic (unigram, bigram, trigram)
4. Custom-trained models with machine-learning logic (classifier-based)

### Step 1: A pre-trained tagger

```python
nltk.pos_tag(word_tokenize("Alice loves painting in the quiet evenings."))
# [('Alice','NNP'), ('loves','VBZ'), ('painting','VBG'), ('in','IN'),
#  ('the','DT'), ('quiet','JJ'), ('evenings','NNS'), ('.','.')]
```

NLTK's default is an averaged-perceptron tagger trained on the Penn Treebank: a feature-based classifier (§9). Every tag here is defensible. "Painting" as VBG (gerund) is reasonable, though you could argue for NN.

### Step 2: Rule-based corrections, and a bug

```python
def custom_tagger(pos_tags):
    modified_tags = []
    for word, tag in pos_tags:
        if word.lower() == "painting":
            modified_tags.append((word, "NN"))
        elif word.lower() == "evenings":
            modified_tags.append((word, "NN"))
        else:
            modified_tags.append((word, tag))
        return modified_tags          # ← indented inside the loop
```

The idea is post-correcting a statistical tagger with domain rules (§4). But **the `return` sits inside the `for` loop**, so the function returns after the first word. The saved output confirms it: `Custom POS Tags: [('Alice', 'NNP')]`. Moving `return` one level out fixes it.

Two more things worth noticing:

- The second rule tags "evenings" as **NN (singular)**, but the original **NNS (plural)** was correct. It's a good example of how hand-written rules can make things worse, and why rules need testing against a tagged sample.
- Hard-coding single words doesn't scale. Real rule systems use patterns (suffixes, context) or learned corrections (Brill tagging).

### Step 3: Train your own taggers on the Penn Treebank

- **Data:** NLTK's `treebank` sample, with **3,914** tagged sentences from the Wall Street Journal.
- **Split:** 80/20 by sentence (`train_test_split(..., random_state=42)`), giving **3,131 train / 783 test** sentences. Splitting by sentence rather than by word keeps sentences whole, which context-based taggers need.

| Tagger | Test accuracy | What it uses (concept) |
| --- | --- | --- |
| `UnigramTagger` | 88.27% | each word's most frequent tag (§5) |
| `BigramTagger(backoff=unigram)` | 89.12% | plus the previous tag, falling back to unigram (§6) |
| `TrigramTagger(backoff=bigram)` | 89.15% | plus the previous two tags (§6) |
| `ClassifierBasedPOSTagger` | **93.75%** | word, suffix, shape and context features, with Naive Bayes (§9) |

**Reading the results:**

- **The unigram baseline is already strong.** 88% from "most common tag per word" shows how much information the word itself carries.
- **Context adds less than you'd expect** with n-grams (+0.85 points for bigram, then +0.03 for trigram). With only about 3,100 training sentences, most trigram contexts are never seen, so the trigram tagger mostly falls back to the bigram one: the **sparsity** problem in §6.
- **Features beat counts.** The classifier gains 4.6 points over the trigram tagger because features like suffixes and capitalisation **generalise to words and contexts never seen in training**.

### Step 4: The unknown-word test

```python
sent = "The capital of India is New Delhi"
unigram_tagger.tag(tokens)
# [... ('New','NNP'), ('Delhi', None)]
classifier_tagger.tag(tokens)
# [... ('New','NNP'), ('Delhi', 'NNP')]
```

The notebook then searches the whole treebank for "Delhi" and finds nothing: it isn't in the training data. That's the cleanest demonstration in the folder of §5 vs §9:

- The **unigram** tagger has no entry for "Delhi" and no final fallback, so it returns `None`. (The bigram and trigram taggers back off to it for unseen contexts, so they'd hit the same dead end.)
- The **classifier** sees features (capitalised, follows an NNP, sentence-final) and correctly guesses **NNP**.

Adding a `DefaultTagger('NN')` or a `RegexpTagger` at the end of the backoff chain would stop the `None`s, though a default of NN would still mislabel "Delhi" (it should be NNP). That's another argument for features.

## Notebook 2: spaCy's tagger

[pos_tagging_spacy.ipynb](../pos_tagging_spacy.ipynb) uses spaCy's `en_core_web_sm`, a small neural pipeline (§11) that tags, parses and finds entities in one pass.

### Two tag sets per token

```
She      PRON   PRP
wished   VERB   VBD
could    AUX    MD
desert   VERB   VB      ← the verb
him      PRON   PRP
in       ADP    IN
the      DET    DT
desert   NOUN   NN      ← the noun
```

- `token.pos_` is the **coarse Universal tag** and `token.tag_` the **fine Penn Treebank tag** (§2).
- **The ambiguity is resolved:** the same word "desert" gets VERB/VB after the modal "could" and NOUN/NN after "the". The model uses context, as in §3.

### Capitalisation changes the answer

```
"UpGrad is teaching …"   →  UpGrad  PROPN  NNP
"upGrad is teaching …"   →  upGrad  NOUN   NN
```

The model leans heavily on capitalisation as a cue for proper nouns (§9). The brand's real lower-case spelling gets tagged as a common noun. It's a small example of why domain names and brands often need custom rules or custom NER training (§13).

### Tokenisation shapes the tags

On "Apple is looking at buying UK-based start-up for $1 billion", spaCy splits "UK-based" into `UK` / `-` / `based` and "start-up" into `start` / `-` / `up`, then tags each piece (`HYPH` for the hyphens, `$` as SYM, `1` and `billion` as NUM). Tagging is only as good as the tokenisation underneath it. (A typo in that cell, "couApple", also gets tagged PROPN/NNP, which shows how readily unknown capitalised strings become proper nouns.)

## What these notebooks show

1. **The whole history of POS tagging in miniature:** rules → counts → n-grams with backoff → feature-based classifiers → neural pipelines, with accuracy rising at each step.
2. **Unknown words are the real test.** Count-based taggers return `None`, while feature-based and neural taggers generalise.
3. **Context resolves ambiguity** ("desert" the verb vs the noun), and **surface cues can mislead** (UpGrad vs upGrad).
4. **Rules need tests.** Both the early-`return` bug and the NNS → NN mistake would be caught by checking the output against a small gold-standard sample.

## If I extended this today

1. Fix `custom_tagger` (return after the loop, keep NNS for "evenings") and add a few unit tests.
2. Complete the backoff chain: `RegexpTagger` for suffixes, capitals and digits, then `DefaultTagger('NN')`.
3. Implement an **HMM tagger with Viterbi** from scratch (§7, §8) on the same split, and compare with the n-gram taggers.
4. Train a **CRF** with `sklearn-crfsuite` (§10) and compare with the classifier tagger.
5. Evaluate spaCy's `en_core_web_sm` and a transformer model on the same 783 test sentences, mapping tag sets where needed.
6. Move on to **dependency parsing** (active vs passive voice detection) and **custom NER** with IOB tags (§12, §13).

---

← [Concepts](1-concepts.md) · [Cheat sheet and self-check →](3-cheatsheet-and-questions.md)
