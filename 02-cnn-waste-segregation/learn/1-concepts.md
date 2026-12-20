# Convolutional neural networks, from scratch to advanced

This guide starts from a single artificial neuron, builds up to how neural networks learn, and then shows why images need a special architecture, the CNN. It ends with modern practice: deeper architectures, transfer learning and augmentation. [2-project-walkthrough.md](2-project-walkthrough.md) applies each idea to the waste-segregation model.

Contents
1. [From linear regression to a neuron](#1-from-linear-regression-to-a-neuron)
2. [Activation functions](#2-activation-functions)
3. [Neural networks and the feedforward pass](#3-neural-networks-and-the-feedforward-pass)
4. [How networks learn: loss, backpropagation, optimisers](#4-how-networks-learn-loss-backpropagation-optimisers)
5. [Why plain networks struggle with images](#5-why-plain-networks-struggle-with-images)
6. [Images as numbers](#6-images-as-numbers)
7. [The convolution operation](#7-the-convolution-operation)
8. [Stride, padding and output size](#8-stride-padding-and-output-size)
9. [Feature maps, depth and parameter counts](#9-feature-maps-depth-and-parameter-counts)
10. [Pooling](#10-pooling)
11. [Flatten, dense layers and softmax](#11-flatten-dense-layers-and-softmax)
12. [Training deep networks well: regularisation and callbacks](#12-training-deep-networks-well-regularisation-and-callbacks)
13. [Evaluating a classifier](#13-evaluating-a-classifier)
14. [Famous architectures: VGG, Inception, ResNet](#14-famous-architectures-vgg-inception-resnet)
15. [Transfer learning and data augmentation](#15-transfer-learning-and-data-augmentation)
16. [Beyond classification, and what came next](#16-beyond-classification-and-what-came-next)

---

## 1. From linear regression to a neuron

A **perceptron** takes inputs, multiplies each by a weight, adds a bias, and passes the result through an **activation function**:

```
z = w1·x1 + w2·x2 + … + wn·xn + b       (exactly a linear regression)
a = f(z)                                 (the activation adds the "decision")
```

The original perceptron used a step function (output 1 if z > 0, else 0), which makes it a linear classifier: it draws a straight line (or hyperplane) between two classes. A single perceptron famously can't solve XOR, because no straight line separates XOR's classes. Stacking neurons into layers fixes that.

## 2. Activation functions

Without a non-linear activation, any stack of layers collapses into one linear function, so depth would be useless. Common choices:

| Activation | Formula | Range | Used for |
| --- | --- | --- | --- |
| Sigmoid | 1 / (1 + e⁻ᶻ) | (0, 1) | binary output, gates in LSTMs |
| Tanh | (eᶻ − e⁻ᶻ)/(eᶻ + e⁻ᶻ) | (−1, 1) | zero-centred hidden layers, RNNs |
| ReLU | max(0, z) | [0, ∞) | default for hidden layers in CNNs |
| Leaky ReLU | max(0.01z, z) | (−∞, ∞) | avoids "dead" ReLUs, common in GANs |
| Softmax | eᶻⁱ / Σ eᶻʲ | (0, 1), sums to 1 | multi-class output layer |

Sigmoid and tanh **saturate**: for large |z| their gradient is close to 0, so deep stacks of them learn slowly (the vanishing gradient problem). ReLU's gradient is exactly 1 for positive inputs, which is a big reason deep networks became trainable.

## 3. Neural networks and the feedforward pass

A **multilayer perceptron (MLP)** has an input layer, one or more hidden layers, and an output layer. Every neuron in one layer connects to every neuron in the next (a *dense* or *fully connected* layer). For layer `l`:

```
z⁽ˡ⁾ = W⁽ˡ⁾ · a⁽ˡ⁻¹⁾ + b⁽ˡ⁾
a⁽ˡ⁾ = f(z⁽ˡ⁾)
```

Running the input through every layer to get a prediction is the **feedforward** pass. Each layer learns a new representation of its input. Early layers learn simple patterns, and later layers combine them into more abstract ones. The [TensorFlow Playground](https://playground.tensorflow.org/) is the best way to see this: add hidden neurons and watch a network bend its decision boundary around a spiral.

## 4. How networks learn: loss, backpropagation, optimisers

**Loss function.** This measures how wrong the prediction is:
- Regression: mean squared error.
- Binary classification: binary cross-entropy, `−[y·log(p) + (1 − y)·log(1 − p)]`.
- Multi-class: **categorical cross-entropy**, `−Σ yₖ·log(pₖ)` with one-hot `y`. It only looks at the probability assigned to the true class, and punishes confident wrong answers heavily.

**Backpropagation.** This uses the chain rule to compute how much each weight contributed to the loss, working backwards from the output layer. For a weight in an earlier layer, the gradient is a product of derivatives along the path from that weight to the loss. That product is why saturating activations cause vanishing gradients: multiply many numbers below 1 and the result shrinks towards zero.

**Gradient descent.** This updates each weight against its gradient: `w ← w − α · ∂L/∂w`. It's the same idea as in linear regression, only with millions of parameters and a non-convex loss surface, so there's no guarantee of a global minimum. In practice, good local minima are fine.

**Mini-batches and epochs.** Training uses small batches (for example 32 images) per update. One pass over the whole training set is one **epoch**.

**Optimisers.** These improve on plain gradient descent:
- **Momentum** smooths updates by remembering past gradients.
- **RMSprop** adapts the learning rate per parameter.
- **Adam** combines momentum and RMSprop. It's the usual default and the one used in the project.

## 5. Why plain networks struggle with images

Take a modest 128 × 128 colour image: 49,152 numbers. A dense layer of 512 neurons on top of that needs about **25 million weights** for a single layer. Worse, an MLP treats every pixel as an unrelated input. It doesn't know that neighbouring pixels belong together, and a cat in the top-left corner looks completely different to it from the same cat in the bottom-right.

Images have structure an architecture can exploit:
- **Locality.** Useful patterns (edges, corners, textures) are small and local.
- **Translation invariance.** A pattern means the same thing wherever it appears.
- **Hierarchy.** Edges make textures, textures make parts, and parts make objects.

CNNs build these three ideas directly into the network. They were inspired by experiments on the visual cortex, where individual neurons respond to small regions of the visual field and to specific orientations.

## 6. Images as numbers

- A **greyscale** image is a 2D matrix of pixel intensities, usually integers from 0 (black) to 255 (white).
- A **colour** image has three **channels** (red, green and blue), so it's a 3D array of height × width × 3. A pure red pixel is (255, 0, 0) and white is (255, 255, 255).
- Before training, pixels are usually **normalised** to [0, 1] by dividing by 255, which keeps activations and gradients in a healthy range.

## 7. The convolution operation

A **filter** (or **kernel**) is a small matrix of weights, for example 3 × 3. Convolution slides the filter across the image. At each position, it multiplies the filter element-wise with the patch of image under it and sums the result to a single number.

```
Image patch      Filter (vertical edge)       Output
[10 10 0]        [1 0 −1]
[10 10 0]   ⊙    [1 0 −1]    → sum =  10+10+10 − 0 − 0 − 0 = 30
[10 10 0]        [1 0 −1]
```

A large output means "this patch looks like the pattern the filter encodes". Here, it's a bright-to-dark vertical edge.

Two ideas make this efficient:

- **Local connectivity.** Each output depends only on a small patch (the **receptive field**), not the whole image.
- **Weight sharing.** The same filter is used at every position. One 3 × 3 × 3 filter has just 27 weights + 1 bias, however large the image is, and it detects its pattern anywhere.

In a CNN, filters aren't designed by hand. They start random and are **learned by backpropagation**. The first layer typically learns edge and colour detectors on its own.

**Convolution in depth.** For a colour image, a filter has the same depth as its input (3 × 3 × 3 for RGB). It convolves all channels at once and sums them into **one 2D output**. To detect many patterns, use many filters and stack their outputs.

## 8. Stride, padding and output size

- **Stride (S)** is how many pixels the filter moves at each step. Stride 1 captures fine detail. Stride 2 halves the output size.
- **Padding (P)** adds a border of (usually zero) pixels around the input. Without it, the output shrinks with every layer, and border pixels are seen less often than central ones. "Same" padding keeps the output the same size as the input. "Valid" means no padding.

The output size for an n × n input, a k × k filter, padding P and stride S is:

```
output = ⌊(n + 2P − k) / S⌋ + 1
```

Example from the project: a 128 × 128 input, a 3 × 3 filter, no padding, stride 1 gives (128 − 3)/1 + 1 = **126**.

## 9. Feature maps, depth and parameter counts

Applying one filter (plus bias and activation, usually ReLU) produces one **feature map**. A convolutional layer with 32 filters produces 32 feature maps, so its output is h × w × 32. The next layer's filters then have depth 32.

**Parameters in a conv layer** = (k × k × input_channels + 1) × number_of_filters.

| Layer | Calculation | Parameters |
| --- | --- | --- |
| Conv 3×3, 3 → 32 channels | (3·3·3 + 1) · 32 | 896 |
| Conv 3×3, 32 → 64 | (3·3·32 + 1) · 64 | 18,496 |
| Conv 3×3, 64 → 128 | (3·3·64 + 1) · 128 | 73,856 |

These are exactly the counts in the project's model summary. Compare them with the dense layer in section 11.

## 10. Pooling

**Pooling** shrinks each feature map to make the representation compact and a little more robust to small shifts:

- **Max pooling** (most common) keeps the largest value in each window. If a feature was detected anywhere in the window, it counts as detected.
- **Average pooling** keeps the mean.

A 2 × 2 max pool with stride 2 halves height and width and leaves depth unchanged. It has **no learnable parameters**. Use the same output-size formula with P = 0: (126 − 2)/2 + 1 = 63.

The classic pattern repeats `CONV → ReLU → (CONV → ReLU) → POOL`: convolutions extract features, and pooling periodically shrinks the spatial size while the number of channels grows.

## 11. Flatten, dense layers and softmax

After the convolutional blocks, the 3D feature volume is **flattened** into one long vector and fed to one or more **dense** layers, which combine features from the whole image. The final dense layer has one neuron per class, with **softmax** to turn scores into probabilities that sum to 1.

```
INPUT → [(CONV → ReLU) × X → POOL] × Y → FLATTEN → (DENSE → ReLU) × Z → DENSE → SOFTMAX
```

**Where the parameters actually live.** In the project, flattening a 14 × 14 × 128 volume gives 25,088 values. A dense layer of 512 neurons on top needs 25,088 × 512 + 512 ≈ **12.8 million** weights, about **98% of the whole model**, against fewer than 100,000 for all three conv layers together. This is why modern networks replace flatten-plus-dense with **global average pooling** (average each feature map down to a single number), which removes most of those weights and much of the overfitting risk.

## 12. Training deep networks well: regularisation and callbacks

- **Overfitting** is the usual enemy: training accuracy climbs while validation accuracy stalls.
- **Dropout** randomly switches off a fraction of neurons (for example 25% or 50%) at each training step, so the network can't rely on any one neuron. It acts like averaging many smaller networks. It's switched off automatically at prediction time.
- **Batch normalisation** normalises each layer's inputs over the mini-batch (to zero mean and unit variance, then a learned scale and shift). It allows higher learning rates, speeds up training, and adds a mild regularising effect. Its moving mean and variance are the "non-trainable parameters" in a Keras summary.
- **L2 weight decay** penalises large weights, as ridge regression does.
- **Callbacks** control training from outside:
  - `EarlyStopping` stops when validation loss stops improving and can restore the best weights.
  - `ModelCheckpoint` saves the best model seen so far.
  - `ReduceLROnPlateau` lowers the learning rate when progress stalls, so the optimiser can settle into a minimum.

## 13. Evaluating a classifier

- **Accuracy** is the fraction correct. It's misleading with imbalanced classes: if 30% of images are plastic, always guessing "plastic" scores 30%.
- **Precision** for a class: of the items predicted as that class, how many were right.
- **Recall** for a class: of the items truly in that class, how many were found.
- **F1** is the harmonic mean of precision and recall.
- **Macro average** treats every class equally. **Weighted average** weights by class size.
- **Confusion matrix:** rows are true classes, columns predicted ones. The off-diagonal cells show *which* classes get mixed up, which is often the most useful diagnostic.
- **Stratified splitting** keeps each class's proportion the same in train and validation, which matters when classes are imbalanced.

## 14. Famous architectures: VGG, Inception, ResNet

The ImageNet challenge (about 1.2 million images, 1,000 classes) drove CNN progress:

- **AlexNet (2012)** showed that a deep CNN trained on GPUs, with ReLU and dropout, could beat hand-engineered features by a wide margin.
- **VGG (2014)** used only small 3 × 3 filters, stacked deep. Two stacked 3 × 3 convolutions see the same 5 × 5 region as one 5 × 5 filter, but with fewer parameters and an extra non-linearity. Simple, but heavy: about 138 million parameters.
- **GoogLeNet / Inception (2014)** runs 1 × 1, 3 × 3 and 5 × 5 convolutions and pooling in parallel and concatenates them. **1 × 1 convolutions** cheaply reduce the number of channels first. It's far more parameter-efficient than VGG.
- **ResNet (2015)** found that simply adding layers made even *training* error worse: the degradation problem. **Skip (residual) connections** fix it by letting each block learn a correction to its input: `output = F(x) + x`. Gradients flow straight through the shortcut, so networks with 100+ layers train well. ResNet reached about 3.6% top-5 error, better than the estimated human level.
- Later families focus on efficiency: **MobileNet** (depthwise separable convolutions, for phones) and **EfficientNet** (scales depth, width and resolution together).

## 15. Transfer learning and data augmentation

**Transfer learning.** A network trained on ImageNet has already learned general visual features: edges, textures, shapes. Instead of starting from random weights:

1. Take a pre-trained backbone (for example ResNet50 or EfficientNetB0) and remove its classification head.
2. **Freeze** the backbone and train a new small head for your classes.
3. Optionally **fine-tune**: unfreeze the top layers and train with a small learning rate.

With a few thousand images, as in the project, this nearly always beats training from scratch by a wide margin, because the hard part (learning to see) is already done.

**Data augmentation** creates realistic variations of training images on the fly: flips, small rotations, zooms, shifts, brightness and contrast changes. The model sees a slightly different version every epoch, which reduces overfitting and teaches invariance to things that shouldn't change the label. In Keras these are layers such as `RandomFlip`, `RandomRotation` and `RandomZoom`, placed at the start of the model. Augmentation can also oversample rare classes to counter imbalance. **Class weights** in the loss are the other common fix for imbalance.

## 16. Beyond classification, and what came next

- **Object detection** draws boxes around each object: two-stage R-CNN models, and single-stage YOLO and SSD.
- **Semantic segmentation** labels every pixel, with U-Net and its encoder-decoder skip connections. For waste sorting on a conveyor belt, detection or segmentation is the realistic next step, because a single image can hold several items.
- **Vision Transformers (ViT)** split an image into patches and use self-attention instead of convolution. With enough data, or pre-training, they match or beat CNNs, and hybrid models combine both.
- **Generative models** (project 05) run the process in reverse: transposed convolutions turn a vector into an image.

---

Next: [how these ideas were used in the waste-segregation project →](2-project-walkthrough.md)
