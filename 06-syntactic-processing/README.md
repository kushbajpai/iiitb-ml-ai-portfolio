# 06 · Syntactic processing: POS tagging

> These are guided exercises from the programme's live sessions on syntactic processing.

| Notebook | What it covers |
| --- | --- |
| [pos_tagging_ngram_vs_classifier.ipynb](pos_tagging_ngram_vs_classifier.ipynb) | Rule-based fixes on NLTK's tagger, then unigram, bigram, trigram and classifier-based taggers trained on the Penn Treebank sample |
| [pos_tagging_spacy.ipynb](pos_tagging_spacy.ipynb) | spaCy's `en_core_web_sm` coarse (`pos_`) and fine (`tag_`) tags, including ambiguous words like "desert" |

**Learn the topic:** [concepts from scratch to advanced](learn/1-concepts.md) · [how it was used in this project](learn/2-project-walkthrough.md) · [cheat sheet and self-check](learn/3-cheatsheet-and-questions.md)

## Problem
The aim is to understand how part-of-speech taggers work, and how much context and learned features help compared with frequency-based rules.

## Data
The NLTK `treebank` corpus (a Penn Treebank sample of about 3,900 tagged sentences), downloaded with `nltk.download`, plus a few hand-written sentences.

## Approach
80/20 split of tagged sentences. Each n-gram tagger backs off to the previous one. The classifier-based tagger (`ClassifierBasedPOSTagger`) learns from word and context features.

## Result
| Tagger (test accuracy) | Accuracy |
| --- | --- |
| Unigram | 88.27% |
| Bigram (backs off to unigram) | 89.12% |
| Trigram (backs off to bigram) | 89.15% |
| Classifier-based | **93.75%** |

The n-gram taggers return `None` for unseen words such as "Delhi". The classifier-based tagger tags it correctly as NNP.

The notebook's `custom_tagger` rule-correction example has its `return` inside the loop, so it only returns the first word. [The walkthrough](learn/2-project-walkthrough.md#step-2-rule-based-corrections-and-a-bug) explains the fix.

## What I'd do next
- Add a regex or default-tag backoff for unknown words, and compare with spaCy's and a transformer tagger's accuracy on the same split.
