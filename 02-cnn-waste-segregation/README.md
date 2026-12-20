# 02 · Waste segregation with a CNN

**Notebook:** [cnn_waste_segregation.ipynb](cnn_waste_segregation.ipynb)

**Learn the topic:** [concepts from scratch to advanced](learn/1-concepts.md) · [how it was used in this project](learn/2-project-walkthrough.md) · [cheat sheet and self-check](learn/3-cheatsheet-and-questions.md)

## Problem
The goal is to sort waste images into seven material classes, so that recycling can be automated and less waste goes to landfill.

## Data
About 7,600 PNG images in 7 folders: Cardboard, Food_Waste, Glass, Metal, Other, Paper and Plastic. The classes are imbalanced: Plastic has 2,295 images and Cardboard has 540. The dataset was provided with the course and isn't redistributed here.

## Approach
- Images resized to 128×128 and labels one-hot encoded, with a stratified 80/20 train/validation split.
- A CNN built from scratch: 3 convolution blocks (ReLU, batch normalisation, max-pooling), dropout, dense layers and a softmax output.
- Trained with Adam and categorical cross-entropy, using early stopping, checkpointing and learning-rate reduction on a plateau.

## Result
| Metric (validation, 1,525 images) | Value |
| --- | --- |
| Accuracy | **67.9%** |
| Weighted F1 | **0.67** |
| Best class | Plastic, recall 0.81 |
| Hardest class | Other, recall 0.38 |

Training accuracy reached about 95% while validation stayed near 68%, so the model overfits.

## What I'd do next
- Fine-tune a pre-trained backbone (EfficientNet or ResNet) instead of training from scratch.
- Add data augmentation and class weights to deal with the imbalance and the overfitting.
