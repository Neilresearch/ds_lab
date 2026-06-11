---
name: explain-ml-code
description: Use this skill when reading machine learning model code and explaining how the implementation maps to the underlying math, training algorithm, prediction logic, and tests.
---

# Explain ML Code

## Purpose

This skill is for understanding machine learning model code from first principles.

The goal is not to paraphrase code line by line.
The goal is to connect implementation details to mathematical ideas.

## Workflow

When explaining model code, follow this order:

1. Identify the model type and its purpose.
2. Identify the public API:
   - constructor
   - fit
   - predict
   - predict_proba
   - transform
   - score
3. Explain the learned parameters.
4. Explain the hyperparameters.
5. Map the code to the mathematical objective or decision rule.
6. Explain the training process.
7. Explain the prediction process.
8. Explain input and output shapes.
9. Identify numerical assumptions and edge cases.
10. Suggest tests or experiments that would verify understanding.

## Explanation rules

Do not translate code line by line unless asked.

Prefer this structure:

- What the code is trying to implement
- What mathematical object each major variable represents
- What happens during training
- What happens during prediction
- What assumptions the implementation makes
- What could go wrong
- How to test it

## Required checks

When reading code, always check for:

- shape assumptions
- dtype assumptions
- random seed behavior
- convergence condition
- numerical stability
- data leakage
- future information leakage
- mutable state bugs
- mismatch between training and prediction logic

## Model-specific focus

For linear models, focus on:

- loss function
- coefficients
- intercept
- closed-form solution or gradient descent
- regularization if present

For logistic models, focus on:

- sigmoid or softmax
- log loss
- gradient
- decision threshold
- probability calibration

For tree models, focus on:

- split criterion
- split search
- stopping rules
- leaf value
- recursion behavior

For clustering models, focus on:

- objective
- assignment step
- update step
- convergence
- initialization

For decomposition models, focus on:

- matrix shapes
- centering
- covariance or SVD
- explained variance
- transform/inverse_transform logic

## Final response format

At the end, summarize:

1. What model this code implements.
2. The core mathematical idea.
3. The training flow.
4. The prediction flow.
5. The most important assumptions.
6. The most useful tests to write next.