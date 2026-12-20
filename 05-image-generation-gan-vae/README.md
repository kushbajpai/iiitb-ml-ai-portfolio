# 05 · Image generation: GAN and VAE

> These are guided exercises that follow the programme's demonstration notebooks.

| Notebook | What it covers |
| --- | --- |
| [working_with_images.ipynb](working_with_images.ipynb) | Image basics with Pillow, NumPy and Matplotlib: loading, arrays, resizing, cropping, rotating, grayscale and filters |
| [gan_fashion_mnist.ipynb](gan_fashion_mnist.ipynb) | A DCGAN-style generator and discriminator trained adversarially to produce new clothing images |
| [vae_fashion_mnist.ipynb](vae_fashion_mnist.ipynb) | A convolutional VAE (sampler, encoder, decoder) that generates images and visualises the 2-D latent space |

**Learn the topic:** [concepts from scratch to advanced](learn/1-concepts.md) · [how it was used in this project](learn/2-project-walkthrough.md) · [cheat sheet and self-check](learn/3-cheatsheet-and-questions.md)

## Problem
The goal is to learn how generative models create new, realistic images, and how GANs and VAEs differ in training and in output.

## Data
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 70,000 grayscale 28×28 images of clothing, loaded through `keras.datasets`. Nothing needs downloading by hand.

## Approach
- **GAN:** the generator maps a latent vector through transposed convolutions to an image, and the discriminator is a CNN that tells real from fake. The two are trained with alternating binary cross-entropy losses.
- **VAE:** the encoder maps an image to a mean and log-variance, the reparameterised sampler draws a latent vector, and the decoder reconstructs the image. The loss is reconstruction plus KL divergence.

## Result
These are generative models, so the results are the sample grids in each notebook. For the VAE, total loss fell to **278.5** after 5 epochs (reconstruction 271.3, KL 7.2), and the encoded images form distinct clusters by garment type in the latent space.

## What I'd do next
- Measure sample quality with FID instead of judging it by eye.
- Extend to a conditional GAN or VAE so a garment class can be requested, then move on to latent diffusion.
