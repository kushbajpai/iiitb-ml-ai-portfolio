# Generative models: cheat sheet and self-check

## Formulas at a glance

| Idea | Formula |
| --- | --- |
| Pixel scaling to [0, 1] | x / 255 |
| Pixel scaling to [−1, 1] | x / 127.5 − 1 |
| Reparameterisation | z = μ + exp(½ log σ²) ⊙ ε, ε ~ N(0, I) |
| KL to N(0, I) | −½ Σ (1 + log σ² − μ² − σ²) |
| VAE loss (negative ELBO) | reconstruction + KL (β·KL for a β-VAE) |
| GAN objective | min_G max_D E[log D(x)] + E[log(1 − D(G(z)))] |
| D loss | BCE(1, D(x)) + BCE(0, D(G(z))) |
| G loss (non-saturating) | BCE(1, D(G(z))) |
| Transposed conv output (padding 'same') | input size × stride |

## Matching the output layer to the data

| Data range | Generator or decoder output activation | Display |
| --- | --- | --- |
| [0, 1] | sigmoid | as is |
| [−1, 1] | tanh | 0.5·x + 0.5 |

## A standard DCGAN generator and discriminator for 28 × 28

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def generator(latent_dim=100):
    return keras.Sequential([
        layers.Input((latent_dim,)),
        layers.Dense(7*7*128, use_bias=False), layers.BatchNormalization(), layers.ReLU(),
        layers.Reshape((7, 7, 128)),
        layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),   # 14×14
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(1, 4, strides=2, padding="same", activation="tanh"), # 28×28
    ])

def discriminator():
    return keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Conv2D(64, 4, strides=2, padding="same"), layers.LeakyReLU(0.2),     # 14×14
        layers.Conv2D(128, 4, strides=2, padding="same"),                            # 7×7
        layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Flatten(), layers.Dense(1),                                           # logit
    ])

X = X * 2.0 - 1.0                                   # data to [−1, 1] to match tanh
opt_g = keras.optimizers.Adam(2e-4, beta_1=0.5)
opt_d = keras.optimizers.Adam(2e-4, beta_1=0.5)
fixed_noise = tf.random.normal([16, 100])           # reuse every epoch to track progress
```

## Self-check questions

<details><summary>1. What's the difference between a discriminative and a generative model?</summary>

A discriminative model learns P(y | x), for example the label given an image. A generative model learns the data distribution P(x), so it can sample new examples.
</details>

<details><summary>2. Why can't you sample a random z from a plain autoencoder and expect a good image?</summary>

Its latent space is irregular. Training codes form scattered clusters with gaps, and the decoder has never learned what to produce for points in the gaps.
</details>

<details><summary>3. What do the two terms of the VAE loss pull towards?</summary>

Reconstruction pushes for distinct, informative codes that rebuild the input precisely. KL pushes every input's code distribution towards N(0, I). The balance gives a latent space that's both informative and smooth.
</details>

<details><summary>4. Why is the reparameterisation trick needed?</summary>

Sampling isn't differentiable. Writing z = μ + σ·ε with external noise ε makes z a differentiable function of μ and σ, so gradients reach the encoder.
</details>

<details><summary>5. In the project's VAE, KL rose from 2.5 to 9.0 and then fell to 7.2. Why?</summary>

At first the encoder carries little information, so the codes sit near the prior (low KL) and reconstruction is poor. As it learns to encode useful detail, the codes move away from the prior (KL rises), and then the two terms settle into a balance.
</details>

<details><summary>6. Why did the project's latent grid over [−1, 1]² show almost only tops?</summary>

The encoded data wasn't centred on the origin after 5 epochs (z[0] ran from about −4 to 1, z[1] from −0.5 to 3). The [−1, 1]² window covered only the region where tops are encoded. The grid range should come from the encoded data, or the model needs more training.
</details>

<details><summary>7. Describe one GAN training step.</summary>

Generate fakes from noise. Update D to output 1 for real and 0 for fake. Then update G so that D outputs 1 for its fakes, with D's weights held fixed during G's update.
</details>

<details><summary>8. What's mode collapse?</summary>

The generator produces only a few kinds of output that reliably fool the discriminator, instead of the full variety in the data. For example, it only ever draws trousers.
</details>

<details><summary>9. What's wrong with the project GAN's output scaling?</summary>

Real data is in [0, 1], the generator's output is unbounded (no activation), and display assumes [−1, 1] (0.5x + 0.5). The standard fix is data in [−1, 1], a tanh output, and that same display formula.
</details>

<details><summary>10. Why are VAE samples blurrier than GAN samples?</summary>

A pixel-wise reconstruction loss is minimised by predicting the average of the plausible outputs, and averages of images are blurry. A GAN's discriminator penalises anything unrealistic, including blur.
</details>

<details><summary>11. What does FID measure, and is lower or higher better?</summary>

The distance between the feature statistics (mean and covariance) of real and generated images in a pre-trained network's feature space. Lower is better.
</details>

<details><summary>12. How does a diffusion model generate an image?</summary>

It starts from pure Gaussian noise and repeatedly applies a trained network that predicts and removes a little noise, step by step, until a clean image remains. Latent diffusion does this inside a VAE's latent space to save compute.
</details>

## Where this sits in the programme

- **Course:** GenAI elective. Image-generation models (GANs and VAEs) and the working-with-images material, which leads on to diffusion models.
- **Related live sessions:** the transformers theory session, which covers the attention mechanism that modern text-to-image models use for conditioning.

## Further reading

- Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) (VAE). Also see [Keras's VAE example](https://keras.io/examples/generative/vae/).
- Goodfellow et al., [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661), and Radford et al., [DCGAN](https://arxiv.org/abs/1511.06434).
- [TensorFlow DCGAN tutorial](https://www.tensorflow.org/tutorials/generative/dcgan)
- Lilian Weng, [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), and Rombach et al., [Latent Diffusion](https://arxiv.org/abs/2112.10752).

---

← [Project walkthrough](2-project-walkthrough.md) · [Back to project README](../README.md)
