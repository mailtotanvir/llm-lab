import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

sys.path.insert(0, str(SRC))

from graph import (
    Node,
    ComputationGraph,
    build_demo_graph,
)


def test_node_connection():

    a = Node("A")
    b = Node("B")

    a.connect(b)

    assert b in a.children
    assert a in b.parents


def test_graph_contains_five_nodes():

    graph = build_demo_graph()

    assert len(graph.nodes) == 5


def test_forward_order():

    graph = build_demo_graph()

    names = [
        node.name
        for node in graph.forward_order()
    ]

    assert names == [
        "Input",
        "Linear-1",
        "ReLU",
        "Linear-2",
        "CrossEntropyLoss",
    ]


def test_backward_order():

    graph = build_demo_graph()

    names = [
        node.name
        for node in graph.backward_order()
    ]

    assert names == [
        "CrossEntropyLoss",
        "Linear-2",
        "ReLU",
        "Linear-1",
        "Input",
    ]


def test_parent_child_relationships():

    graph = build_demo_graph()

    nodes = {
        node.name: node
        for node in graph.nodes
    }

    assert nodes["Linear-1"] in nodes["Input"].children

    assert nodes["Input"] in nodes["Linear-1"].parents

    assert nodes["ReLU"] in nodes["Linear-1"].children

    assert nodes["Linear-2"] in nodes["ReLU"].children

    assert nodes["CrossEntropyLoss"] in nodes["Linear-2"].children


def test_single_root():

    graph = build_demo_graph()

    roots = [
        node
        for node in graph.nodes
        if len(node.parents) == 0
    ]

    assert len(roots) == 1

    assert roots[0].name == "Input"


def test_single_leaf():

    graph = build_demo_graph()

    leaves = [
        node
        for node in graph.nodes
        if len(node.children) == 0
    ]

    assert len(leaves) == 1

    assert leaves[0].name == "CrossEntropyLoss"


def test_every_edge_is_bidirectional():

    graph = build_demo_graph()

    for node in graph.nodes:

        for child in node.children:

            assert node in child.parents


def test_graph_is_connected():

    graph = build_demo_graph()

    visited = set()

    stack = [graph.nodes[0]]

    while stack:

        node = stack.pop()

        if node in visited:
            continue

        visited.add(node)

        stack.extend(node.children)

    assert len(visited) == len(graph.nodes)


def test_backward_is_reverse_of_forward():

    graph = build_demo_graph()

    forward = [
        n.name
        for n in graph.forward_order()
    ]

    backward = [
        n.name
        for n in graph.backward_order()
    ]

    assert backward == list(reversed(forward))
