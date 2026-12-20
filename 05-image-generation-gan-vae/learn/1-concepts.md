# Generative models for images, from scratch to advanced

This guide moves from "what is an image to a computer" through autoencoders to the two classic deep generative models, VAEs and GANs, then on to how they're evaluated and what replaced them (diffusion models). [2-project-walkthrough.md](2-project-walkthrough.md) applies it to the three notebooks in this folder.

It builds on the CNN material in [project 02's guide](../../02-cnn-waste-segregation/learn/1-concepts.md): convolutions, pooling, batch normalisation.

Contents
1. [Images as data](#1-images-as-data)
2. [Discriminative vs generative models](#2-discriminative-vs-generative-models)
3. [Going up: transposed convolutions](#3-going-up-transposed-convolutions)
4. [Autoencoders](#4-autoencoders)
5. [Why plain autoencoders can't generate](#5-why-plain-autoencoders-cant-generate)
6. [Variational autoencoders](#6-variational-autoencoders)
7. [The VAE loss: reconstruction plus KL](#7-the-vae-loss-reconstruction-plus-kl)
8. [The reparameterisation trick](#8-the-reparameterisation-trick)
9. [Generative adversarial networks](#9-generative-adversarial-networks)
10. [Training a GAN step by step](#10-training-a-gan-step-by-step)
11. [Why GANs are hard to train](#11-why-gans-are-hard-to-train)
12. [DCGAN guidelines and later GANs](#12-dcgan-guidelines-and-later-gans)
13. [VAE vs GAN](#13-vae-vs-gan)
14. [Evaluating generated images](#14-evaluating-generated-images)
15. [Diffusion models and what came next](#15-diffusion-models-and-what-came-next)
16. [Responsible use](#16-responsible-use)

---

## 1. Images as data

- An image is a grid of **pixels**. Greyscale is a 2D array (H × W), and colour is 3D (H × W × 3 for RGB). Some formats add a fourth **alpha** channel for transparency (RGBA).
- Pixel values are usually 8-bit integers from 0 to 255. Before modelling, they're scaled to **[0, 1]** (divide by 255) or **[−1, 1]** (divide by 127.5, subtract 1). The model's output layer must produce the **same range** as the data it's trained on.
- Common operations with Pillow and NumPy: load, convert mode (`RGB`, `L` for greyscale), resize, crop, rotate, flip, filter (blur, sharpen, edge detection). Each one is just arithmetic on the array, and many are also data-augmentation steps.
- **Fashion-MNIST** (used in both models here) has 70,000 greyscale 28 × 28 images of 10 clothing types. It's a drop-in replacement for handwritten-digit MNIST that's harder and more realistic.

## 2. Discriminative vs generative models

- A **discriminative** model learns P(label | image): "is this a shirt or a shoe?" Every model in projects 01–04 is discriminative.
- A **generative** model learns P(image) itself, the distribution of the data, so it can **sample new images** that look like they came from the training set.

The difficulty is scale. A 28 × 28 image is a point in a 784-dimensional space, and realistic images occupy a tiny, oddly shaped region of it. Generative models learn a mapping from a simple, low-dimensional **latent space** (for example, random numbers from a normal distribution) to that region.

## 3. Going up: transposed convolutions

Classifiers shrink images to labels. Generators must **grow** vectors into images:

- **Transposed convolution** (`Conv2DTranspose`, sometimes called "deconvolution") is a learnable upsampling layer. With stride 2 it roughly doubles the height and width: 7 × 7 → 14 × 14 → 28 × 28.
- The alternative is **upsampling followed by a normal convolution** (`UpSampling2D` + `Conv2D`), which avoids the checkerboard artefacts transposed convolutions sometimes create.
- A typical decoder or generator: `Dense → Reshape to a small feature map → [Conv2DTranspose → BatchNorm → activation] × k → output layer with 1 or 3 channels`.

## 4. Autoencoders

An **autoencoder** learns to copy its input through a bottleneck:

```
image (784) → encoder → z (e.g. 2–32 numbers) → decoder → reconstructed image (784)
```

It's trained to minimise **reconstruction loss** (MSE, or binary cross-entropy for pixels in [0, 1]). The bottleneck forces the encoder to keep only the most important information. Autoencoders are useful for dimensionality reduction (a non-linear PCA), denoising (train on noisy input with a clean target), and **anomaly detection** (unusual inputs reconstruct badly).

## 5. Why plain autoencoders can't generate

To generate, you'd like to pick a random `z` and decode it. But a plain autoencoder's latent space is **irregular**: codes for training images form scattered clusters with empty gaps between them. A random `z` in a gap decodes into garbage, because nothing in training told the decoder what those regions should look like. The space isn't smooth or continuous.

## 6. Variational autoencoders

A **VAE** (Kingma and Welling, 2013) makes the latent space regular by making the encoder **probabilistic**:

- Instead of one point, the encoder outputs the parameters of a Gaussian for each input: a **mean μ** and a **log-variance log σ²** per latent dimension.
- A latent vector is **sampled** from that Gaussian and decoded.
- A penalty pushes every input's Gaussian towards a **standard normal N(0, I)**.

As a result, the codes overlap and fill the space around the origin smoothly. Nearby points decode into similar images, and moving between two points gives a gradual **morph** from one garment to another. To generate, sample `z ~ N(0, I)` and decode.

## 7. The VAE loss: reconstruction plus KL

```
Loss = Reconstruction loss + KL divergence
     = E[ −log p(x | z) ]  +  KL( q(z | x) ‖ N(0, I) )
```

- **Reconstruction:** how well the decoded image matches the input. For pixels in [0, 1] this is binary cross-entropy summed over all 784 pixels.
- **KL divergence:** how far the encoder's Gaussian is from the standard normal. For a diagonal Gaussian it has a closed form:

```
KL = −½ Σ_j ( 1 + log σ_j² − μ_j² − σ_j² )
```

The two terms pull against each other. Reconstruction wants distinct, precise codes for each image, while KL wants every code to look like N(0, I). The balance gives a latent space that's both informative and smooth. **β-VAE** multiplies the KL term by β > 1 to encourage more *disentangled* latent dimensions (one dimension for sleeve length, another for brightness), at some cost to sharpness.

The total is the negative of the **evidence lower bound (ELBO)**: minimising this loss maximises a lower bound on the likelihood of the data.

## 8. The reparameterisation trick

Backpropagation can't flow through a random sampling step. The fix is to move the randomness outside:

```
ε ~ N(0, I)                 (random, no parameters)
z = μ + σ ⊙ ε  =  μ + exp(½ · log σ²) ⊙ ε
```

Now `z` is a deterministic, differentiable function of μ and σ (plus an external noise input), so gradients reach the encoder. Predicting log σ² instead of σ keeps the variance positive without any constraints.

## 9. Generative adversarial networks

A **GAN** (Goodfellow et al., 2014) trains two networks against each other:

- The **generator G** maps random noise `z` to a fake image. It never sees real images directly.
- The **discriminator D** is a binary classifier: real image or generated one?

It's a counterfeiter and a detective. The detective gets better at spotting fakes, so the counterfeiter must make better fakes, and so on. Formally, it's a **minimax game**:

```
min_G max_D  E_x[ log D(x) ] + E_z[ log(1 − D(G(z))) ]
```

At the theoretical equilibrium, G reproduces the data distribution exactly and D outputs 0.5 for everything.

## 10. Training a GAN step by step

For each batch:

1. Sample noise `z` and generate fake images `G(z)`.
2. **Discriminator step:** compute D's loss on real images (target 1) and fakes (target 0) with binary cross-entropy, and update **only D's** weights.
3. **Generator step:** compute G's loss as how far D(G(z)) is from 1, so G is rewarded for fooling D. Update **only G's** weights.

In practice G maximises log D(G(z)) instead of minimising log(1 − D(G(z))). This "non-saturating" loss gives stronger gradients early on, when D easily rejects every fake. In code, that's just "use label 1 for fakes in the generator's loss".

In TensorFlow this is a custom training step with two `GradientTape`s, one per network, each applying its own optimiser. That's exactly the structure of the project's GAN notebook.

## 11. Why GANs are hard to train

- **No single loss to watch.** The losses of G and D oscillate as they compete. Falling generator loss doesn't necessarily mean better images, so you have to look at samples.
- **Mode collapse.** G finds a few outputs that fool D and produces only those (say, only trousers), ignoring the variety in the data.
- **Discriminator overpowering.** If D becomes perfect too quickly, its gradients to G vanish and G stops learning.
- **Non-convergence.** The two-player game can cycle instead of settling.
- **Sensitivity** to architecture, learning rates and initialisation.

Remedies include balanced capacity and learning rates, label smoothing (real target 0.9), adding noise to D's inputs, the Wasserstein loss with gradient penalty (WGAN-GP), spectral normalisation, and mini-batch discrimination.

## 12. DCGAN guidelines and later GANs

**DCGAN** (Radford et al., 2015) made convolutional GANs train reliably with a set of rules that are still the default starting point:

- Replace pooling with **strided convolutions** (in D) and **strided transposed convolutions** (in G).
- Use **batch normalisation** in both networks, except G's output layer and D's input layer.
- **ReLU** in G (with **tanh** on the output, with data scaled to [−1, 1]), and **LeakyReLU** in D.
- No dense hidden layers in deeper architectures.
- Adam with learning rate 0.0002 and β₁ = 0.5.

Notable later GANs:
- **Conditional GAN (cGAN):** feed a class label to both G and D, so you can ask for "a sneaker".
- **Pix2Pix and CycleGAN:** image-to-image translation (sketch to photo, horse to zebra), with or without paired data.
- **ProGAN, StyleGAN 1–3:** grow resolution progressively and control style per layer. Photorealistic faces at 1024 × 1024.
- **BigGAN:** class-conditional generation on ImageNet at scale.

## 13. VAE vs GAN

| | VAE | GAN |
| --- | --- | --- |
| Training | stable, one clear loss | adversarial and fragile |
| Sample quality | often blurry (the loss averages over possibilities) | sharp and realistic |
| Diversity | good coverage of the data | prone to mode collapse |
| Latent space | smooth, has an encoder (image → z) | no encoder by default |
| Likelihood | gives a lower bound (ELBO) | none |
| Good for | representation learning, interpolation, anomaly detection | high-fidelity image synthesis |

The VAE's blurriness comes from pixel-wise reconstruction losses: when unsure, predicting the *average* of the possibilities minimises the loss, and an average of plausible images is blurry. GANs have no such averaging pressure, because D penalises anything that looks unreal.

## 14. Evaluating generated images

Judging by eye doesn't scale or compare well. Standard metrics:

- **Inception Score (IS):** uses a pre-trained classifier. Each sample should be confidently classified (quality), and samples should spread across classes (diversity). Higher is better.
- **Fréchet Inception Distance (FID):** compares the mean and covariance of real and generated images in a pre-trained network's feature space. **Lower is better**, and it's the most widely used metric. It needs thousands of samples to be stable.
- **Precision and recall for generative models:** separate quality (do fakes look real?) from coverage (is all of the real data represented?).
- For VAEs, the ELBO value and reconstruction error on held-out data.

## 15. Diffusion models and what came next

**Diffusion models** now dominate image generation:

- **Forward process:** gradually add Gaussian noise to an image over many steps until it's pure noise.
- **Reverse process:** train a network (usually a U-Net) to **predict and remove the noise** at each step. To generate, start from pure noise and denoise step by step.
- Training is a simple, stable regression on the noise, with no adversarial game, and samples are both diverse and high-quality.
- **Latent diffusion** runs the process inside a VAE's compressed latent space rather than on pixels, which is far cheaper. This connects directly to the VAE in this folder: a VAE encoder and decoder wrap the diffusion model.
- **Text conditioning:** a text encoder (such as CLIP) guides the denoising through cross-attention, and **classifier-free guidance** controls how strongly the image follows the prompt.

Other directions include flow matching, consistency models (generation in very few steps), diffusion transformers, and autoregressive image generation inside multimodal LLMs.

## 16. Responsible use

Generative image models raise real concerns: deepfakes and misinformation, consent and the use of copyrighted training data, and biases inherited from training sets. Practical safeguards include provenance and watermarking standards (such as C2PA content credentials), dataset documentation, and filters on both prompts and outputs.

---

Next: [how these ideas were used in the GAN and VAE notebooks →](2-project-walkthrough.md)
