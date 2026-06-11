---
name: implement-ml-model
description: Use this skill when implementing a machine learning model from scratch for educational purposes. The workflow must cover math objective, algorithm derivation, code implementation, tests, and learning notes.
---

# Implement ML Model From Scratch

## Purpose

This skill is for implementing machine learning models from scratch in a way that helps the user understand the model deeply.

The goal is not production performance.
The goal is conceptual correctness, readable code, and verifiable behavior.

## Workflow

When asked to implement a model, follow this order:

1. Explain the model conceptually.
2. Define the mathematical objective or decision rule.
3. Derive the training algorithm.
4. Derive the prediction algorithm.
5. Specify input and output shapes.
6. Propose the file changes.
7. Implement the smallest useful version.
8. Add tests using toy examples.
9. Run the relevant tests.
10. Summarize what was learned.

Do not write code before explaining the math and algorithm.

## Required implementation style

Use:
- Python
- NumPy
- sklearn-like API when appropriate

Prefer APIs such as:

```python
model = Model(...)
model.fit(X, y)
pred = model.predict(X)