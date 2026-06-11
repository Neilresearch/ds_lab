---
name: debug-ml-implementation
description: Use this skill when a from-scratch machine learning implementation has incorrect results, failing tests, shape errors, non-converging loss, numerical instability, or mismatch with manual/sklearn behavior.
---

# Debug ML Implementation

## Purpose

This skill is for debugging machine learning models implemented from scratch.

The goal is not to randomly patch code.
The goal is to locate the smallest root cause by checking math, shapes, training logic, prediction logic, tests, and numerical stability.

## Workflow

When debugging, follow this order:

1. Reproduce the failure.
2. Read the error message, failing test, or suspicious output.
3. Identify the model and intended algorithm.
4. Check input and output shapes.
5. Check the mathematical formula used in code.
6. Check learned parameters and hyperparameters.
7. Check training logic.
8. Check prediction logic.
9. Check numerical stability.
10. Propose the smallest fix.
11. Run the smallest relevant verification.

Do not rewrite the whole model unless the implementation is structurally wrong.

## Required diagnosis

Always check:

- whether `X` is expected to be 2D
- whether `y` is expected to be 1D or 2D
- whether bias/intercept is handled consistently
- whether training and prediction use the same feature convention
- whether random seeds affect the result
- whether loss is averaged or summed consistently
- whether gradients have the correct sign
- whether matrix multiplication dimensions are correct
- whether numerical operations may divide by zero, overflow, or invert singular matrices

## Common model-specific bugs

For Linear Regression, check:

- intercept column added during training but not prediction
- using inverse instead of pseudo-inverse on singular data
- wrong coefficient/intercept slicing
- y shape `(n, 1)` versus `(n,)`
- inconsistent MSE definition

For Logistic Regression, check:

- sigmoid overflow
- wrong log-loss sign
- gradient sign reversed
- threshold mismatch
- labels expected as 0/1 but passed as -1/1
- missing probability clipping

For KNN, check:

- distance axis
- voting tie behavior
- train/test leakage
- wrong sorting direction
- k larger than number of samples

For Decision Tree, check:

- split criterion direction
- empty child split
- stopping condition
- leaf prediction
- recursion depth
- classification versus regression leaf values

For PCA, check:

- centering
- covariance shape
- eigenvector ordering
- transform shape
- explained variance calculation
- sign ambiguity of components

## Fixing rules

When making a fix:

- prefer the smallest patch
- preserve the public API
- preserve educational readability
- add a regression test if the bug is non-trivial
- explain why the previous implementation was wrong

## Final response format

At the end, report:

1. Symptom.
2. Root cause.
3. Minimal fix.
4. Files changed.
5. Verification run.
6. Remaining risks.