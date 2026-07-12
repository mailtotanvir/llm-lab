# Phase-1 Mini Deep Learning Framework

## From Tensors to a Trainable Neural Network

---

## Purpose

This laboratory builds a miniature deep learning framework from first principles.

The objective is not to compete with PyTorch.

The objective is to understand what exists underneath a modern deep learning framework.

By implementing each component ourselves, we expose the hidden machinery:

    Data
      |
      v
    Tensor
      |
      v
    Automatic Differentiation
      |
      v
    Layers
      |
      v
    Parameters
      |
      v
    Optimization
      |
      v
    Training
      |
      v
    Checkpointing


The learning philosophy:

"Build a small version to understand the large version."

---

# Starting Point: Phase-0

Phase-0 implemented computational primitives.

Created concepts:

- tensor representation
- shapes
- indexing
- flatten
- reshape
- transpose
- element-wise operations
- matrix operations

At the end of Phase-0 we could manipulate numerical objects.

The missing question:

How does a machine learn?

Learning requires:

1. remembering computations
2. calculating gradients
3. updating parameters

This is the purpose of Phase-1.

---

# Phase-1 Architecture

The framework evolved into the following structure:


    nn/

        core/

            TensorValue
                |
                +-- data
                +-- gradients
                +-- computation graph
                +-- backward()

            Parameter
                |
                +-- trainable values

            Module
                |
                +-- parameter registry
                +-- child modules
                +-- training mode
                +-- state management


        layers/

            Linear
            Sigmoid
            Tanh
            ReLU


        losses/

            MSELoss
            BinaryCrossEntropy


        optim/

            SGD


        training/

            Trainer


        checkpoint/

            save_checkpoint
            load_checkpoint


This is the same fundamental architecture used by larger frameworks.

---

# Lesson 1: Automatic Differentiation

Normal programming:

    z = x * y

stores only the result.

Example:

    z = 6


An autodiff system stores history:

    z

    |
    multiply

    /     \

   x       y


When:

    z.backward()

is called, the framework walks backward through the graph.

This calculates:

    dz/dx
    dz/dy


Automatic differentiation is the foundation of neural network learning.

---

# Lesson 2: TensorValue

TensorValue extends a numerical array.

It contains:

- numerical data
- gradient storage
- previous operations
- backward functions


Conceptually:

    TensorValue

        data

        grad

        parents

        operation


Every operation creates a graph.

Example:

    x
     \
      multiply ---> output
     /
    y


The graph allows gradients to flow backward.

---

# Lesson 3: Parameters

A neural network contains numbers that must change.

Example:

Linear layer:

    y = xW + b


The trainable objects are:

    W

    b


These become:

    Parameter


A Parameter means:

"This value should be updated during training."


---

# Lesson 4: Module System

A neural network is a collection of components.

Example:


    Neural Network

          |

       Module

          |

    +-----------+

    Linear

    Activation

    Linear


The Module abstraction provides:

- parameters()
- zero_grad()
- train()
- eval()
- state_dict()
- load_state_dict()


This creates the backbone of a reusable framework.

---

# Lesson 5: Linear Layer

The first real neural network layer.


Mathematical operation:


    y = xW + b


Implementation teaches:

- matrix multiplication
- parameter storage
- forward propagation
- gradient flow


Input:

    batch x features


Output:

    batch x outputs


The Linear layer is the basic building block of neural networks.

---

# Lesson 6: Activation Functions

A stack of only linear layers is still linear.

Example:


    Linear

       |

    Linear

       |

    Linear


can collapse into one linear transformation.


Activation functions introduce non-linearity.


Implemented:

- Sigmoid
- Tanh
- ReLU


Example:


    Input

      |

    Linear

      |

    Tanh

      |

    Linear

      |

    Prediction


---

# Lesson 7: Loss Functions

A model needs a measurement of error.


Prediction:

    0.8


Target:

    1.0


Loss:

    How wrong is the prediction?


Implemented:

- Mean Squared Error
- Binary Cross Entropy


Training flow:


    prediction

         |

         v

       loss

         |

         v

     backward()

         |

         v

     gradients


---

# Lesson 8: Optimizer

Gradients tell the direction.

The optimizer decides the movement.


SGD:


    new_parameter =
        old_parameter - learning_rate * gradient


Repeated small updates create learning.

---

# Lesson 9: Training Loop

The complete learning algorithm:


    repeat for epochs:

        prediction = model(input)

        loss = loss_function(
            prediction,
            target
        )

        loss.backward()

        optimizer.step()


This loop is the heart of almost every neural network.

---

# Lesson 10: XOR Experiment

The XOR problem:


    Input        Output

    0 0             0

    0 1             1

    1 0             1

    1 1             0


A single linear model cannot solve XOR.

The experiment demonstrates:

- hidden layers
- nonlinear activation
- gradient descent
- parameter learning


Result:

    Accuracy: 1.0


The network learned the XOR relationship.

---

# Lesson 11: Checkpointing

A trained model must survive program shutdown.


Saving:

    model

      |

      v

    state_dict()

      |

      v

    disk


Loading:


    disk

      |

      v

    load_state_dict()

      |

      v

    model


Checkpointing introduces model persistence.

---

# Engineering Lessons

## 1. Architecture Emerges From Requirements

The framework grew naturally.

Need gradients:

    TensorValue


Need trainable values:

    Parameter


Need organized models:

    Module


Need reusable learning:

    Trainer


Need persistence:

    Checkpoint


Good architecture often emerges from solving real problems.

---

## 2. Tests Are Documentation

Tests define the framework contract.


Examples:


test_linear.py

Question:

Does Linear produce correct outputs?


test_optimizer.py

Question:

Does SGD update parameters?


test_checkpoint.py

Question:

Can a model be restored?


Tests are executable explanations.

---

## 3. Small Frameworks Reveal Big Frameworks

Large frameworks:


    PyTorch Tensor

    PyTorch Module

    PyTorch Parameter

    PyTorch Optimizer

    state_dict()


Our framework:


    TensorValue

    Module

    Parameter

    SGD

    state_dict()


The ideas are the same.

The difference is scale.

---

# Current Capability

At the end of Phase-1:


Implemented:

- tensor operations
- autograd engine
- gradients
- layers
- activations
- loss functions
- optimizer
- training loop
- evaluation
- checkpointing


Validation:

    26 tests passed


The framework can:

- build a neural network
- train on examples
- evaluate predictions
- save and restore models


---

# Future Direction

Natural next extensions:


    mini batching

          |

    better optimizers

          |

    convolution

          |

    attention

          |

    transformers

          |

    LLM components


The goal is understanding the foundations behind modern AI systems.

---

# Final Reflection

This laboratory moved from:

    numbers


to:


    a machine that learns from examples


The distance between these two ideas is the foundation of deep learning.

