# Mini Autograd Engine & Neural Network from Scratch

This project is a from-scratch implementation of automatic differentiation and a small neural network framework, inspired by PyTorch and Karpathy’s micrograd.
The goal is to understand **backpropagation, computation graphs, and neural networks at a fundamental level**, without relying on existing deep learning libraries.

---

## What’s in this project

### 1. `Value`: a scalar with automatic differentiation

I implemented a `Value` class that:

* stores a scalar (`data`)
* tracks how it was computed (its parents and operation)
* accumulates gradients via backpropagation

Each mathematical operation (`+`, `*`, `**`, `/`, `exp`, `tanh`, etc.) creates a new `Value` and defines a local `_backward()` function, encoding the derivative using the chain rule.

A topological sort of the computation graph is used to ensure gradients are propagated in the correct order.

---

### 2. Computation graph visualization

Using Graphviz, the project can:

* trace the computation graph from any output
* visualize nodes (values), operations, and gradients
* help debug and *see* how backpropagation works

This makes the abstract idea of backprop concrete and inspectable.

---

### 3. Manual backpropagation (no PyTorch autograd)

The `backward()` method:

* builds a topological ordering of the graph
* initializes the output gradient to 1
* propagates gradients backward using the chain rule

This reproduces how modern ML frameworks compute gradients internally.

---

### 4. Neurons, layers, and an MLP

On top of `Value`, I built:

* `Neuron`: computes `w·x + b` followed by `tanh`
* `Layer`: a collection of neurons
* `MLP`: a multi-layer perceptron composed of layers

All parameters are `Value` objects, so gradients flow automatically through the entire network.

---

### 5. Training loop from scratch

The model is trained using:

* mean squared error (MSE) loss
* explicit forward pass
* explicit backward pass
* manual gradient descent updates

No optimizers, no dataloaders, no frameworks — everything is written explicitly to expose the mechanics of learning.


**NOTE: This readme was generated using ChatGPT.**
