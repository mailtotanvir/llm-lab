"""
Computational Graph
===================

This lesson introduces the fundamental abstraction behind
automatic differentiation.

Instead of thinking about "layers", think about a graph.

Example

    x
    │
    ▼
 Linear
    │
    ▼
 ReLU
    │
    ▼
 Linear
    │
    ▼
 Loss

Backpropagation simply walks this graph backwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Node:
    """
    A node in a computation graph.
    """

    name: str

    parents: List["Node"] = field(default_factory=list)

    children: List["Node"] = field(default_factory=list)

    def connect(self, other: "Node") -> None:
        """
        Create a directed edge.

            self ---> other
        """

        self.children.append(other)

        other.parents.append(self)


class ComputationGraph:

    def __init__(self):

        self.nodes: List[Node] = []

    def add(self, node: Node):

        self.nodes.append(node)

    def forward_order(self):
        """
        Return nodes in execution order.

        For this educational example, nodes are inserted
        in topological order.
        """

        return self.nodes

    def backward_order(self):
        """
        Reverse traversal.

        Backpropagation executes from loss back to inputs.
        """

        return list(reversed(self.nodes))


def build_demo_graph():

    graph = ComputationGraph()

    x = Node("Input")

    linear1 = Node("Linear-1")

    relu = Node("ReLU")

    linear2 = Node("Linear-2")

    loss = Node("CrossEntropyLoss")

    x.connect(linear1)

    linear1.connect(relu)

    relu.connect(linear2)

    linear2.connect(loss)

    for node in [
        x,
        linear1,
        relu,
        linear2,
        loss,
    ]:
        graph.add(node)

    return graph


if __name__ == "__main__":

    graph = build_demo_graph()

    print("Forward Pass")
    print("------------")

    for node in graph.forward_order():
        print(node.name)

    print()

    print("Backward Pass")
    print("-------------")

    for node in graph.backward_order():
        print(node.name)
