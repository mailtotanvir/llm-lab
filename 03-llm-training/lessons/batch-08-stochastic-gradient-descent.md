# Batch 08 — Stochastic Gradient Descent

## Learning Objective

Understand why modern neural networks do not usually train using the entire dataset for every parameter update.

Batch 07 introduced gradient descent:

[
\theta_{new} = \theta - \eta \nabla_\theta L
]

where:

* (\theta) represents model parameters
* (\eta) is the learning rate
* (\nabla_\theta L) is the gradient of the loss

The missing question was:

How do we compute this gradient efficiently when the dataset becomes extremely large?

Stochastic Gradient Descent provides the answer.

---

# From Gradient Descent to SGD

## Full Batch Gradient Descent

The classical approach:

```
Entire Dataset
      |
      v
Compute Loss
      |
      v
Compute Gradient
      |
      v
Update Parameters
```

The gradient represents the entire dataset.

Advantages:

* stable updates
* exact gradient estimate

Disadvantages:

* expensive for large datasets
* slow updates
* requires loading the entire dataset

---

# Mini-Batch SGD

Instead of using every example, we use a small subset.

```
Dataset

   |
   v

Mini Batch

   |
   v

Approximate Gradient

   |
   v

Parameter Update
```

The update rule remains identical:

[
\theta_{new}=\theta-\eta\nabla_\theta L_{batch}
]

The only difference is that the gradient is computed from a smaller sample.

---

# Why SGD Works

The mini-batch gradient is not the exact gradient:

[
\nabla L_{batch} \neq \nabla L_{full}
]

but it is an estimate:

[
\nabla L_{batch}\approx\nabla L_{full}
]

Repeated updates allow the model to move toward a good solution.

The noise is not only tolerated.

It can help optimization by preventing the model from getting stuck in poor regions.

---

# The Training Experiment

We trained:

[
y=wx+b
]

using data generated from:

[
y=3x+2
]

Initial parameters:

```
w = 0
b = 0
```

The training loop:

```
Create mini batches

        |

Forward pass

        |

Compute loss

        |

Compute gradients

        |

SGD parameter update
```

The model learned approximately:

```
w ≈ 3
b ≈ 2
```

---

# Learning Rate Behavior

During experimentation we observed three important cases.

## Learning Rate Too Large

Example:

```
learning_rate = 0.01
```

Result:

```
Loss increases
Parameters explode
Training diverges
```

Reason:

Large updates push parameters away from the minimum.

This creates a feedback loop:

```
Large parameter update

        |

Larger prediction error

        |

Larger gradient

        |

Even larger update
```

---

## Learning Rate Too Small

Example:

```
learning_rate = 0.0001
```

Result:

```
Training becomes stable
Learning becomes slow
```

The model improves but requires many more iterations.

---

## Appropriate Learning Rate

Example:

```
learning_rate = 0.001
```

Result:

```
Loss decreases
Parameters approach target values
```

The correct learning rate depends on:

* model architecture
* dataset
* optimizer
* batch size

---

# Batch Size

Batch size controls the amount of data used for each update.

Small batch:

```
less memory
more noisy gradients
more updates
```

Large batch:

```
more memory
more stable gradients
fewer updates
```

Large language model training carefully balances:

* GPU memory
* throughput
* optimization stability

---

# Architecture Insight

The responsibility separation is important.

Data handling:

```
DataLoader

creates batches
```

Optimization:

```
Optimizer

updates parameters
```

Training control:

```
Trainer

coordinates the process
```

This separation is why frameworks like PyTorch can support many different models and training strategies.

---

# Connection to LLM Training

Training GPT follows the same fundamental process:

```
Token Dataset

      |

Mini Batch

      |

Transformer Forward Pass

      |

Cross Entropy Loss

      |

Backpropagation

      |

Optimizer Update
```

The difference is scale.

GPT training may involve:

* billions of parameters
* trillions of tokens
* thousands of GPUs

but the optimization principle remains SGD-based.

---

# Key Lessons

After Batch 08:

We understand:

* why full-batch training does not scale
* why mini-batches are used
* why SGD gradients are noisy
* why learning rate matters
* why optimization can diverge
* why practical training requires additional techniques

---

# Next Batch

Batch 09 introduces Gradient Accumulation.

The question:

What happens when we want a large batch size but cannot fit that batch into memory?

The solution:

```
Micro Batch
      |
      v
Accumulate Gradients
      |
      v
Large Effective Batch
      |
      v
One Optimizer Update
```

This technique is widely used in large language model training.
