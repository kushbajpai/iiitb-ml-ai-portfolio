# Machine Learning & AI coursework: IIIT Bangalore × upGrad

These are the projects I completed in IIIT Bangalore and upGrad's PG programme in Machine Learning & AI, which I took alongside my work as a backend engineer. They run from classical regression through CNNs, RNNs and NLP to generative models. Each folder has the notebook, rendered on GitHub with its outputs, and a README covering the problem, data, approach, the key metric taken from the notebook, and what I'd do next.

## Projects

| # | Project | Technique | Headline result |
| --- | --- | --- | --- |
| 01 | [Bike-sharing demand](01-linear-regression-bike-sharing/) | Linear regression, RFE, VIF-based feature selection | Test R² **0.80** |
| 02 | [Waste segregation](02-cnn-waste-segregation/) | CNN from scratch (TensorFlow/Keras), 7 classes | Validation accuracy **67.9%** |
| 03 | [Stock price prediction](03-rnn-stock-prices/) | Simple RNN vs LSTM vs GRU, hyperparameter sweep | GRU RMSE **1.43** (MSFT) |
| 04 | [Fake news detection](04-nlp-fake-news-detection/) | spaCy lemmatisation, Word2Vec embeddings, classical classifiers | Accuracy **0.86**, F1 0.857 |
| 05 | [Image generation](05-image-generation-gan-vae/) | GAN and convolutional VAE on Fashion-MNIST | VAE loss 278.5, clustered latent space |
| 06 | [Syntactic processing](06-syntactic-processing/) | N-gram and classifier-based POS taggers, spaCy | Classifier tagger **93.75%** |

## Learning guides
Each project folder has a `learn/` directory that teaches the topic from first principles and then shows how it was applied in that project. Every guide has three parts:

1. **Concepts**: the topic from scratch to advanced, in my own words, drawing on the programme's modules and live sessions.
2. **Project walkthrough**: the notebook step by step, linked back to the concepts, including what I'd now do differently.
3. **Cheat sheet and self-check**: formulas, code snippets and interview-style questions with answers.

| Topic | Guide |
| --- | --- |
| Linear regression | [01 · learn](01-linear-regression-bike-sharing/learn/1-concepts.md) |
| Neural networks and CNNs | [02 · learn](02-cnn-waste-segregation/learn/1-concepts.md) |
| RNNs, LSTMs, GRUs and time series | [03 · learn](03-rnn-stock-prices/learn/1-concepts.md) |
| Text representation and semantic NLP | [04 · learn](04-nlp-fake-news-detection/learn/1-concepts.md) |
| Generative models: VAEs, GANs, diffusion | [05 · learn](05-image-generation-gan-vae/learn/1-concepts.md) |
| Syntactic processing: POS tagging, parsing, NER | [06 · learn](06-syntactic-processing/learn/1-concepts.md) |

Suggested order: 01 → 02 → 03 for the modelling foundations, then 06 → 04 for NLP, and 05 last.

## Tools
Python, pandas, NumPy, scikit-learn, statsmodels, TensorFlow/Keras, NLTK, spaCy, gensim (Word2Vec), Matplotlib and Seaborn, mostly run on Google Colab.

## Running the notebooks
Each notebook has an "Open in Colab" badge, or you can open it in Jupyter. Datasets aren't committed. Each project README links to its source or explains where the data came from, so put the files next to the notebook before running it.

## Credits
- **Ritesh Lath** co-authored the RNN stock price project.
- **Lavakumarreddy** co-authored the fake news detection project.
- The problem statements and starter notebooks come from the IIIT Bangalore × upGrad programme. Projects 01–04 are graded assignments, and their solutions and write-ups are ours. Projects 05 and 06 are guided exercises that follow the programme's demonstration and live-session notebooks.

## License
[MIT](LICENSE) for the code and write-ups. Datasets remain under their original licenses.
