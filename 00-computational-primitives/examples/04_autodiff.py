"""
Automatic differentiation example.

Run:

python examples/04_autodiff.py
"""

from primitives.autodiff import Value


def main():

    x = Value(2)

    y = Value(3)


    z = x*y + x


    print("Forward result")

    print(z)


    z.backward()


    print("\nGradients")

    print("dz/dx =", x.grad)

    print("dz/dy =", y.grad)


if __name__ == "__main__":

    main()