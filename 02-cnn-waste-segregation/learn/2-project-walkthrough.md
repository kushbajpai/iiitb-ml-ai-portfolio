# How CNNs were used in the waste-segregation project

This walks through [cnn_waste_segregation.ipynb](../cnn_waste_segregation.ipynb) and links each step to the concept behind it in [1-concepts.md](1-concepts.md). Numbers come from the notebook's saved outputs.

## The task

Classify a photo of a single waste item into one of **7 material classes** (Cardboard, Food_Waste, Glass, Metal, Other, Paper, Plastic), so that sorting for recycling can be automated. This is multi-class image classification, the classic CNN use case (§5).

## Step 1: Load and explore the images

- Images were unzipped and read folder by folder with Pillow, with the folder name as the label.
- **Class counts:** Plastic 2,295, Paper 1,030, Other 1,010, Food_Waste 1,000, Metal 1,000, Glass 750, Cardboard 540. That's 7,625 images in total, with Plastic about four times as common as Cardboard. This **imbalance** shapes every later decision about splitting and metrics (§13).
- **Image sizes:** the notebook measured the smallest and largest dimensions. Every image was 256 × 256, so no special handling of odd shapes was needed.

## Step 2: Preprocess

| Step | Code | Why (concept) |
| --- | --- | --- |
| Resize 256 → 128 | `img.resize((128, 128))` | Four times fewer pixels makes training much cheaper. Fine detail is traded for speed |
| Label encoding | `np.unique(..., return_inverse=True)` then `to_categorical` | Softmax with categorical cross-entropy needs one-hot targets (§4) |
| Split | `train_test_split(..., test_size=0.2, stratify=labels)` gives 6,100 train and 1,525 validation | Stratification keeps the class imbalance identical in both sets (§13) |
| Normalise | `X / 255.0` when fitting | Puts pixels in [0, 1] so activations and gradients stay well-behaved (§6) |

## Step 3: The architecture

Three convolutional blocks followed by a dense classifier: the textbook `[CONV → POOL] × Y → FLATTEN → DENSE → SOFTMAX` pattern (§11).

| Layer | Output shape | Parameters | Concept |
| --- | --- | --- | --- |
| Conv2D 32 × (3×3), ReLU | 126 × 126 × 32 | 896 | (3·3·3+1)·32. No padding, so 128 → 126 (§8, §9) |
| BatchNorm + MaxPool 2×2 | 63 × 63 × 32 | 128 | Pooling halves the size (§10) |
| Conv2D 64 × (3×3), ReLU | 61 × 61 × 64 | 18,496 | Deeper filters combine earlier features |
| BatchNorm + MaxPool | 30 × 30 × 64 | 256 | |
| Conv2D 128 × (3×3), ReLU | 28 × 28 × 128 | 73,856 | |
| BatchNorm + MaxPool + Dropout 0.25 | 14 × 14 × 128 | 512 | |
| Flatten | 25,088 | 0 | |
| Dense 512, ReLU + BatchNorm + Dropout 0.5 | 512 | **12,845,568** + 2,048 | About 98% of all weights are here (§11) |
| Dense 256, ReLU + BatchNorm + Dropout 0.5 | 256 | 131,328 + 1,024 | |
| Dense 7, softmax | 7 | 1,799 | One probability per class |
| **Total** | | **13,075,911** | 1,984 non-trainable (batch-norm statistics) |

The pattern shows a clear progression: spatial size shrinks (128 → 14) while the number of channels grows (3 → 128), so the network trades *where* for *what*. The table also shows the model's weak spot. The three conv layers that do the actual "seeing" have under 100,000 parameters, while one dense layer has 12.8 million. That dense layer has enough capacity to memorise the 6,100 training images, which is what happened.

**Compile:** Adam optimiser, categorical cross-entropy loss, accuracy as the metric (§4).

## Step 4: Training with callbacks

```python
EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_loss')
ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
model.fit(X_train/255, y_train, validation_data=(X_val/255, y_val), epochs=20, batch_size=32, ...)
```

What happened, from the training log (§12):

| Epoch | Train accuracy | Val accuracy | Val loss | Event |
| --- | --- | --- | --- | --- |
| 1 | 0.27 | 0.10 | 3.14 | |
| 6 | 0.62 | 0.50 | 1.44 | |
| 11 | 0.87 | **0.68** | **1.11** | best val loss, checkpoint saved (this is the reported 67.9%) |
| 14 | 0.94 | 0.61 | 1.31 | learning rate halved to 0.0005 |
| 16 | 0.96 | 0.69 | 1.20 | early stop, weights restored from epoch 11 |

The validation curve is very jumpy in the early epochs (0.39 → 0.31 → 0.50). That's typical of batch normalisation early in training, when its running statistics haven't settled. The growing gap between training accuracy (96% by the end) and validation accuracy (about 68%) is classic **overfitting** (§12). The callbacks did their job by keeping the epoch-11 weights, but they can't fix a model that has too much capacity for its data.

## Step 5: Evaluation

On the 1,525 validation images: **accuracy 67.9%, weighted F1 0.67**.

| Class | Precision | Recall | F1 | What it tells you |
| --- | --- | --- | --- | --- |
| Cardboard | **0.95** | 0.66 | 0.78 | When it says cardboard it's almost always right, but it misses a third of them |
| Plastic | 0.68 | **0.81** | 0.74 | The majority class gets the highest recall: the model leans towards it |
| Food_Waste | 0.64 | 0.78 | 0.71 | Distinctive textures and colours |
| Metal | 0.65 | 0.69 | 0.67 | |
| Glass | 0.69 | 0.62 | 0.65 | Transparent and reflective, so easily confused with plastic |
| Paper | 0.65 | 0.63 | 0.64 | Visually close to cardboard |
| Other | 0.65 | **0.38** | 0.48 | A catch-all class with no consistent look: the hardest by far |

The per-class view tells a richer story than one accuracy number (§13). The model learned materials with distinctive textures well, and struggled with look-alike pairs (paper and cardboard, glass and plastic) and with the "Other" class, which by definition has no shared visual pattern.

**One caution on the numbers.** The same validation set was used for early stopping, checkpointing *and* the final report, so 67.9% is slightly optimistic. A clean setup holds back a separate test set that's only touched once at the end.

## Step 6: What wasn't done

The notebook has an optional data-augmentation section (§15), but its cells were left empty, so the reported model was trained without augmentation. Given the overfitting in step 4, augmentation is the most obvious missing piece.

## What this project shows about CNNs

1. **Convolutions are parameter-efficient, dense layers aren't.** The model summary makes the case for global average pooling better than any textbook.
2. **Training from scratch needs a lot of data.** 6,100 images is small for learning visual features from zero, which is why transfer learning is the industry default.
3. **Imbalance shows up in the errors.** Per-class recall tracks how common or distinctive each class is.
4. **Callbacks limit damage but don't cure overfitting.** They pick the best epoch, but the gap between train and validation needs changes to the data or the architecture.

## If I rebuilt it today

1. **Transfer learning:** EfficientNetB0 or ResNet50 pre-trained on ImageNet, frozen at first, then fine-tune the top blocks. I'd expect a large jump over 68%.
2. **Augmentation:** `RandomFlip`, `RandomRotation(0.1)`, `RandomZoom(0.1)` and brightness/contrast changes, applied to the training set only.
3. **Replace Flatten + Dense(512) with `GlobalAveragePooling2D`**, cutting about 12.8 million parameters.
4. **Class weights** (`class_weight='balanced'`) or oversampling rare classes, so the model stops favouring plastic.
5. **Three-way split** (train, validation, test) so the reported number is unbiased.
6. **Error analysis:** look at misclassified images, especially "Other", and consider whether that class should be split or redefined.

---

← [Concepts](1-concepts.md) · [Cheat sheet and self-check →](3-cheatsheet-and-questions.md)
