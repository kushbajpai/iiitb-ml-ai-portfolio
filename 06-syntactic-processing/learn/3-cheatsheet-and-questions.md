# Syntactic processing: cheat sheet and self-check

## Taggers compared

| Tagger | Uses context? | Handles unknown words? | Decodes the whole sentence? | Type |
| --- | --- | --- | --- | --- |
| Rule-based | via rules | via rules | no | hand-written |
| Unigram | no | no (`None`) | no | counts |
| Bigram / trigram with backoff | previous 1–2 tags | only with a default or regex fallback | no (greedy) | counts |
| HMM + Viterbi | previous tag | needs smoothing or suffix models | **yes** | generative, probabilistic |
| Classifier-based (MaxEnt, NB) | features of neighbours | **yes** (suffix, shape) | no (greedy) | discriminative |
| CRF | features + label transitions | **yes** | **yes** | discriminative, sequence |
| BiLSTM-CRF / transformer | whole sentence | **yes** (subwords, characters) | yes | neural |

## Key formulas

| Idea | Formula |
| --- | --- |
| Unigram tag | argmax_t count(w, t) |
| Transition probability | P(tᵢ | tᵢ₋₁) = count(tᵢ₋₁, tᵢ) / count(tᵢ₋₁) |
| Emission probability | P(w | t) = count(w, t) / count(t) |
| HMM sequence score | Π P(tᵢ | tᵢ₋₁) · P(wᵢ | tᵢ) |
| Viterbi recurrence | V[i][t] = maxₜ′ V[i−1][t′] · P(t | t′) · P(wᵢ | t) |
| Viterbi cost | O(n · T²) instead of Tⁿ |

## Useful snippets

```python
import nltk
from nltk.tag import DefaultTagger, RegexpTagger, UnigramTagger, BigramTagger, TrigramTagger

# A full backoff chain, so no word ever gets None
patterns = [(r'.*ing$', 'VBG'), (r'.*ed$', 'VBD'), (r'.*ly$', 'RB'),
            (r'.*s$', 'NNS'), (r'^-?\d+(\.\d+)?$', 'CD'), (r'^[A-Z].*$', 'NNP')]
t0 = RegexpTagger(patterns, backoff=DefaultTagger('NN'))
t1 = UnigramTagger(train, backoff=t0)
t2 = BigramTagger(train, backoff=t1)
t3 = TrigramTagger(train, backoff=t2)
print(t3.accuracy(test))

# A minimal Viterbi
import numpy as np
def viterbi(words, tags, trans, emit, start):
    n, T = len(words), len(tags)
    V = np.zeros((n, T)); back = np.zeros((n, T), dtype=int)
    for j, t in enumerate(tags):
        V[0, j] = start[t] * emit[t].get(words[0], 1e-6)
    for i in range(1, n):
        for j, t in enumerate(tags):
            scores = [V[i-1, k] * trans[tp].get(t, 1e-6) for k, tp in enumerate(tags)]
            back[i, j] = int(np.argmax(scores))
            V[i, j] = max(scores) * emit[t].get(words[i], 1e-6)
    path = [int(np.argmax(V[-1]))]
    for i in range(n - 1, 0, -1):
        path.append(back[i, path[-1]])
    return [tags[j] for j in reversed(path)]
# (Real implementations work in log space to avoid underflow.)

# spaCy: tags, dependencies and entities in one pass
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying a UK-based start-up for $1 billion")
for tok in doc:
    print(tok.text, tok.pos_, tok.tag_, tok.dep_, tok.head.text)
print([(ent.text, ent.label_) for ent in doc.ents])
```

## Self-check questions

<details><summary>1. What's the difference between open and closed word classes?</summary>

Open classes (nouns, verbs, adjectives, adverbs) constantly gain new words. Closed classes (determiners, pronouns, prepositions, conjunctions) are small and fixed.
</details>

<details><summary>2. What's the difference between spaCy's `pos_` and `tag_`?</summary>

`pos_` is the coarse Universal Dependencies tag (NOUN, VERB, …). `tag_` is the fine-grained Penn Treebank tag (NN, NNS, VBD, …).
</details>

<details><summary>3. Why does a unigram tagger return None for "Delhi"?</summary>

"Delhi" never appears in the training corpus, so there's no tag count to look up, and no default tagger was set as a fallback.
</details>

<details><summary>4. Why did the trigram tagger barely beat the bigram one (89.15% vs 89.12%)?</summary>

Sparsity. With about 3,100 training sentences, most (previous-two-tags, word) combinations were never seen, so the trigram tagger usually backed off to the bigram tagger anyway.
</details>

<details><summary>5. Why did the classifier-based tagger gain more than 4 points?</summary>

Its features (suffixes, capitalisation, neighbouring words and tags) generalise to unseen words and contexts, where count-based taggers have nothing to go on.
</details>

<details><summary>6. In an HMM tagger, what are the hidden states and the observations?</summary>

The tags are the hidden states, and the words are the observations. Transition probabilities link tags to tags, and emission probabilities link tags to words.
</details>

<details><summary>7. Why use Viterbi instead of scoring every possible tag sequence?</summary>

There are Tⁿ sequences: exponential. Viterbi keeps only the best path ending in each tag at each position, which reduces the cost to O(n·T²).
</details>

<details><summary>8. HMM vs CRF: what's the key difference?</summary>

An HMM is generative (it models how tags produce words) and limited to emission and transition probabilities. A CRF is discriminative (it models P(tags | words) directly), so it can use many overlapping features of the whole sentence while still decoding the sequence jointly.
</details>

<details><summary>9. What's wrong with the project's `custom_tagger`?</summary>

`return modified_tags` is inside the `for` loop, so it returns after the first word (the output is just `[('Alice', 'NNP')]`). Also, the "evenings → NN" rule replaces a correct NNS with an incorrect singular tag.
</details>

<details><summary>10. How did spaCy tag the two "desert"s, and what made the difference?</summary>

The first is VERB/VB (after the modal "could") and the second NOUN/NN (after the determiner "the"). The surrounding words decided it.
</details>

<details><summary>11. In IOB tagging, how is "New Delhi" labelled as a location?</summary>

New → B-LOC (beginning), Delhi → I-LOC (inside). Words outside any entity get O.
</details>

<details><summary>12. Constituency vs dependency parsing: what does each produce?</summary>

Constituency parsing produces nested phrases (S → NP VP …) from a grammar. Dependency parsing produces head-to-dependent links between words, labelled with relations such as nsubj and dobj.
</details>

<details><summary>13. Name a real application where POS tags change the output.</summary>

Text-to-speech for heteronyms (desert the noun vs the verb, read in the present vs the past), lemmatisation for search, or keeping only nouns as topic features, as in project 04.
</details>

## Where this sits in the programme

- **Course:** Natural Language Processing. The syntactic processing module (POS tagging, HMMs and Viterbi, constituency and dependency parsing, NER, CRFs, custom NER) and the syntactic processing assignment.
- **Live sessions:** understanding POS tagging, the syntactic processing session (with HMM, Viterbi and CRF material), and the custom NER exercise session.

## Further reading

- Jurafsky and Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), chapters on sequence labelling (POS, NER, HMM, CRF) and dependency parsing.
- [NLTK Book, chapter 5: Categorizing and Tagging Words](https://www.nltk.org/book/ch05.html), which covers the n-gram and backoff taggers used here.
- [spaCy linguistic features guide](https://spacy.io/usage/linguistic-features)
- [Universal Dependencies POS tags](https://universaldependencies.org/u/pos/) and the [Penn Treebank tag list](https://www.ling.upenn.edu/courses/Fall_2003/ling001/penn_treebank_pos.html).

---

← [Project walkthrough](2-project-walkthrough.md) · [Back to project README](../README.md)
