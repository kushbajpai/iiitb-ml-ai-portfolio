# CNNs: cheat sheet and self-check

## Formulas at a glance

| Idea | Formula |
| --- | --- |
| Neuron | a = f(w·x + b) |
| Conv output size | ⌊(n + 2P − k)/S⌋ + 1 |
| Pool output size | ⌊(n − k)/S⌋ + 1 |
| Conv parameters | (k·k·C_in + 1) · C_out |
| Dense parameters | (inputs + 1) · units |
| Batch-norm parameters | 4 · channels (γ and β trainable, moving mean and variance not) |
| Softmax | pᵢ = eᶻⁱ / Σⱼ eᶻʲ |
| Categorical cross-entropy | −Σ yₖ log pₖ |
| Weight update | w ← w − α ∂L/∂w |

## A minimal Keras CNN (with the improvements built in)

```python
from tensorflow import keras
from tensorflow.keras import layers

augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

inputs = keras.Input(shape=(128, 128, 3))
x = augment(inputs)                        # active only during training
x = layers.Rescaling(1/255)(x)
for filters in (32, 64, 128):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
x = layers.GlobalAveragePooling2D()(x)     # replaces Flatten + Dense(512)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(7, activation="softmax")(x)
model = keras.Model(inputs, outputs)
model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
```

And the transfer-learning version:

```python
inputs_224 = keras.Input(shape=(224, 224, 3))   # raw 0–255 pixels: Keras EfficientNet rescales internally
base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                         input_shape=(224, 224, 3))
base.trainable = False                     # stage 1: train the head only
x = base(augment(inputs_224), training=False)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(7, activation="softmax")(x)
# stage 2: base.trainable = True for the top blocks, recompile with lr ≈ 1e-5
```

## Self-check questions

<details><summary>1. Why can't a network without activation functions learn non-linear patterns?</summary>

A composition of linear functions is itself linear: W2(W1x + b1) + b2 = W'x + b'. However many layers you stack, it's equivalent to one linear layer.
</details>

<details><summary>2. Why did ReLU replace sigmoid in hidden layers?</summary>

Sigmoid's gradient is at most 0.25 and close to 0 for large |z|, so gradients shrink as they pass back through many layers. ReLU's gradient is 1 for positive inputs, so it doesn't saturate, and it's cheaper to compute.
</details>

<details><summary>3. What two properties make convolution better than a dense layer for images?</summary>

Local connectivity (each output looks at a small patch) and weight sharing (the same filter is used everywhere). Together they cut parameters dramatically and give translation equivariance: a pattern is detected wherever it appears.
</details>

<details><summary>4. A 128×128×3 input goes through Conv2D(32, 3×3, padding='valid'). What's the output shape and parameter count?</summary>

126 × 126 × 32, and (3·3·3 + 1)·32 = 896 parameters.
</details>

<details><summary>5. Why does max pooling have no trainable parameters?</summary>

It's a fixed operation (take the max of each window). There's nothing to learn.
</details>

<details><summary>6. In the project, 98% of the parameters sit in one layer. Which one, and why is that a problem?</summary>

The Dense(512) layer after Flatten: 25,088 × 512 ≈ 12.8 million weights. That capacity lets the model memorise the training images (96% train vs 68% validation). Global average pooling would remove most of those weights.
</details>

<details><summary>7. What does dropout do at test time?</summary>

Nothing. It's turned off, and all neurons are used. Keras scales activations during training ("inverted dropout") so that no adjustment is needed at inference.
</details>

<details><summary>8. What are the "non-trainable parameters" in the model summary?</summary>

Batch normalisation's moving mean and moving variance. They're updated as running averages during training, not by gradient descent, and they're used at inference instead of per-batch statistics.
</details>

<details><summary>9. Why use a stratified split for this dataset?</summary>

The classes are imbalanced (Plastic is four times Cardboard). A random split could give a validation set with very few cardboard images. Stratifying keeps the class proportions identical.
</details>

<details><summary>10. Cardboard had precision 0.95 and recall 0.66. Explain in plain words.</summary>

When the model says "cardboard" it's right 95% of the time, but it only finds 66% of the actual cardboard images. The rest get labelled as something else, probably paper.
</details>

<details><summary>11. What problem do ResNet's skip connections solve?</summary>

The degradation problem: very deep plain networks get *worse training* error as layers are added, because they're hard to optimise. A skip connection lets a block learn a residual F(x) on top of the identity, and gives gradients a direct path backwards.
</details>

<details><summary>12. Why does transfer learning work for waste images when ImageNet has no "waste" class?</summary>

The early and middle layers learn general visual features (edges, textures, shapes, materials) that apply to almost any images. Only the final layers are specific to ImageNet's classes, and those are the ones you replace.
</details>

<details><summary>13. Why is the 67.9% figure slightly optimistic?</summary>

The validation set also chose the best epoch, through early stopping and checkpointing. The model was selected for doing well on that set, so an untouched test set would probably score a little lower.
</details>

## Where this sits in the programme

- **Course:** Deep Learning. Neural network modules (perceptron, feedforward, backpropagation, a network from scratch on house-price data, TensorFlow fundamentals), the CNN module, and the CNN assignment (this project).
- **Live sessions:** mathematics for deep learning (vectors, matrices, derivatives) and the introduction to neural networks with TensorFlow Playground.

## Further reading

- [CS231n: Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/), Stanford's course notes, especially "Convolutional Networks".
- *Deep Learning with Python* (François Chollet), chapters on convnets and transfer learning.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (ResNet).
- [Keras guide to transfer learning and fine-tuning](https://keras.io/guides/transfer_learning/)

---

← [Project walkthrough](2-project-walkthrough.md) · [Back to project README](../README.md)
