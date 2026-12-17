## What are we building?

We will build a binary classification model using a synthetic dataset.

The dataset will contain two numerical features and two target classes.

We will deliberately use a non-linear dataset so that the neural network has something meaningful to learn.

## Our architecture:
```text
Input: 2 features
        |
        v
Hidden Layer: 16 neurons
        |
        v
ReLU
        |
        v
Hidden Layer: 16 neurons
        |
        v
ReLU
        |
        v
Output Layer: 2 classes
```
The model will learn to classify observations into class 0 or class 1.