# How generative models were used in this folder

These three notebooks are guided exercises that follow the programme's demonstrations. This walkthrough explains what each one does, links every step to [1-concepts.md](1-concepts.md), and points out what a careful reader should notice, including a couple of things worth fixing.

## Notebook 1: Working with images

[working_with_images.ipynb](../working_with_images.ipynb) is the groundwork (§1).

| Step | What it does | Why it matters for generative models |
| --- | --- | --- |
| Load from a URL with `requests` + Pillow | Reads a random 800 × 600 JPEG | Images arrive as files and need decoding |
| `np.array(img)` | Shape `(600, 800, 3)`, dtype `uint8` | Models see this array, not a picture |
| Resize, crop, rotate | Pillow transformations | Inputs must be a fixed size, and these double as augmentations |
| Greyscale (`convert('L')`) | 3 channels → 1 | Fashion-MNIST is single-channel |
| Filters (blur, edges) | Fixed convolution kernels | The hand-made version of what CNN filters learn |

The key idea to carry forward: **a model's output layer must produce the same value range as its training data.** It matters in notebook 3.

## Notebook 2: Variational autoencoder

[vae_fashion_mnist.ipynb](../vae_fashion_mnist.ipynb)

### Data
All 70,000 Fashion-MNIST images (train and test combined), scaled to [0, 1] and reshaped to `(28, 28, 1)`. Labels are loaded only to colour the latent-space plot at the end. Training itself is unsupervised.

### Architecture

**Encoder** (image → distribution over z), §6:

```
28×28×1 → Conv2D(32, 3, stride 2) → 14×14×32
        → Conv2D(64, 3, stride 2) → 7×7×64
        → Flatten (3,136) → Dense(16, ReLU)
        → z_mean (2)  and  z_log_var (2)
        → Sampling layer → z (2)
```

**Sampling layer**, the reparameterisation trick (§8):

```python
epsilon = tf.random.normal(shape=(batch, dim))
return z_mean + tf.exp(0.5 * z_log_var) * epsilon
```

**Decoder** (z → image), §3:

```
z (2) → Dense(7·7·64) → Reshape 7×7×64
      → Conv2DTranspose(64, stride 2) → 14×14
      → Conv2DTranspose(32, stride 2) → 28×28
      → Conv2DTranspose(1, sigmoid)   → 28×28×1, values in [0, 1]
```

The encoder and decoder mirror each other, and the decoder's sigmoid output matches the [0, 1] data, which is correct.

**Latent dimension = 2.** That's tiny, so reconstructions are blurry, but it makes the whole latent space plottable on a flat chart, which is the point of the exercise.

### Custom training step (§7)

The VAE subclasses `keras.Model` and overrides `train_step`:

```python
reconstruction_loss = mean( sum over pixels of binary_crossentropy(data, reconstruction) )
kl_loss = mean( sum over dims of −0.5 · (1 + z_log_var − z_mean² − exp(z_log_var)) )
total_loss = reconstruction_loss + kl_loss
```

It's the textbook ELBO. Summing over the 784 pixels (rather than averaging) keeps the reconstruction and KL terms on comparable scales, so neither one dominates.

### Training: 5 epochs, batch 256, Adam (lr 0.0005)

| Epoch | Total | Reconstruction | KL |
| --- | --- | --- | --- |
| 1 | 440.6 | 438.1 | 2.5 |
| 2 | 333.8 | 326.9 | 6.9 |
| 3 | 300.9 | 291.9 | 9.0 |
| 4 | 287.6 | 279.5 | 8.1 |
| 5 | **278.5** | **271.3** | **7.2** |

How to read it: at the start, the encoder ignores the inputs (KL ≈ 0, everything sits at N(0, 1)) and reconstructions are poor. As the model learns to encode useful information, the KL cost **rises** (the codes move away from the prior), and then settles as the two terms find their balance. That rise-then-settle in KL is the tension in §7 playing out.

### Results, and what the plots reveal

- **Latent scatter** (all 70,000 images encoded and coloured by label): there are clear groups by garment type, even though labels were never used in training. Footwear (sandals, sneakers, ankle boots) sits together on the left, trousers form their own region at the top right, and the upper-body garments (T-shirt, pullover, coat, shirt) overlap in the middle, because at 28 × 28 they genuinely look alike. The encoder has discovered the main visual categories on its own.
- **Latent grid** (a 10 × 10 grid of points over [−1, 1]², decoded): the images change smoothly from cell to cell, which is the continuity the KL term buys (§6). But almost every cell is a **top** (pullovers and T-shirts in varying shades). The scatter explains why. After 5 epochs, the encoded data isn't centred on the origin: it spans roughly −4 to 1 on z[0] and −0.5 to 3 on z[1]. The [−1, 1]² window only covers the region where tops live, so the grid never reaches the footwear or trousers.
- **Random samples** from `z ~ N(0, I)` are blurry, as expected for a 2-D VAE (§13), and lean towards the same garment types for the same reason.

**The lesson:** the KL term pulls the codes *towards* N(0, I), but after only 5 epochs with a 2-D latent space, the aggregate distribution of codes still doesn't match the prior. Sampling from the prior then only explores part of what the model learned. More epochs help, and so does choosing the grid range from the encoded data (for example its 1st to 99th percentiles) rather than a fixed [−1, 1].

## Notebook 3: GAN

[gan_fashion_mnist.ipynb](../gan_fashion_mnist.ipynb)

### Generator (noise → image)

```
z (4) → Dense(28·28·256, no bias) → BatchNorm → LeakyReLU → Reshape 28×28×256
      → Conv2DTranspose(128, stride 1) → BN → LeakyReLU
      → Conv2DTranspose(64,  stride 1) → BN → LeakyReLU
      → Conv2DTranspose(32,  stride 1) → BN → LeakyReLU
      → Conv2DTranspose(1,   stride 1)                  (no activation)
```
About 2.0 million parameters, 0.4 million of them non-trainable batch-norm statistics.

### Discriminator (image → real/fake score)

```
28×28×1 → [Conv2D(32/64/128, stride 1) → LeakyReLU → Dropout(0.3)] × 3
        → Flatten (100,352) → Dense(1)                  (a raw logit)
```

### Loss and optimisers (§10)

```python
cross_entropy = BinaryCrossentropy(from_logits=True)
D loss = CE(ones, D(real)) + CE(zeros, D(fake))
G loss = CE(ones, D(fake))           # the non-saturating generator loss
Adam(lr=0.0005) for each network
```

The training step uses **two GradientTapes**, one per network, each updating only its own weights. This is the standard pattern. Using `from_logits=True` with a linear final layer is the numerically stable way to compute binary cross-entropy.

**Training:** latent size 4, batch 64, 5 epochs over 70,000 images (about 5,470 updates per network).

### Results

The 25 generated samples after 5 epochs are mostly **grey blobs with rough garment outlines**. A few look like bags or tops, several are smears with repeated artefacts, and many look like near-copies of each other: an early sign of mode collapse (§11). That's a normal starting point for a GAN after a few epochs, and the issues below explain most of it.

### Things worth noticing

1. **Output range mismatch.** The real images are scaled to **[0, 1]**, but the generator's last layer has **no activation** (it can output any value), and the plotting code rescales with `0.5 * x + 0.5`, which assumes a **tanh output in [−1, 1]**. The usual DCGAN setup (§12) is: scale the data to [−1, 1] with `X * 2 − 1`, put `activation='tanh'` on the generator's last layer, then `0.5 * x + 0.5` for display. As written, the discriminator can partly tell fakes apart just by their value range.
2. **No down- or upsampling.** Every layer in both networks works at full 28 × 28 resolution with stride 1. That's expensive (one 28 × 28 × 256 dense output is about 200,000 values per sample) and departs from DCGAN's strided design. A 7 → 14 → 28 generator with strided transposed convolutions, and a 28 → 14 → 7 discriminator with strided convolutions, would be lighter and more standard.
3. **A tiny latent space.** With 4 dimensions there's little room to represent the variety of 10 garment types, which encourages mode collapse (§11). DCGANs typically use about 100.
4. **Batches aren't shuffled.** Images are taken in a fixed order every epoch (`X[batch*64 : (batch+1)*64]`). Shuffling each epoch (for example with `tf.data.Dataset.shuffle`) gives the discriminator more varied batches.
5. **Only 5 epochs, and no monitoring.** GANs usually need many more epochs. Saving a grid of samples from a *fixed* noise vector after each epoch is the standard way to watch progress and spot mode collapse.

## What these notebooks show

- **The VAE notebook is a clean, complete implementation** of the textbook model: probabilistic encoder, reparameterisation, mirrored decoder, and ELBO loss in a custom `train_step`. Its latent-space plots show *why* VAEs are useful even when their samples are blurry.
- **The GAN notebook shows the adversarial training loop** clearly: two networks, two tapes, two optimisers, non-saturating loss. Its architecture and scaling are where it departs from best practice, which makes it a good starting point for experiments.
- Put side by side, they show the trade-off in §13: stable training and a meaningful latent space (VAE) versus sharper samples from a more fragile process (GAN).

## If I extended this today

1. Fix the GAN's scaling (data in [−1, 1], tanh output), switch to strided DCGAN blocks, use latent size 100, shuffle batches, and train for about 50 epochs while saving fixed-noise sample grids.
2. Measure **FID** (§14) for both models instead of judging by eye.
3. Build a **conditional** GAN or VAE, so a specific garment class can be requested (§12).
4. Give the VAE a held-out test set and try latent sizes of 8–32 for sharper reconstructions. Then use its latent space for a small **latent diffusion** model (§15).

---

← [Concepts](1-concepts.md) · [Cheat sheet and self-check →](3-cheatsheet-and-questions.md)
