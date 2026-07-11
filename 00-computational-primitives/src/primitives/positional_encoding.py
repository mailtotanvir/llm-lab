"""
positional_encoding.py
======================

Transformers have no recurrence.

They need explicit information about order.

This module implements:

- sinusoidal positional encoding
- rotary-style helper functions
"""

from __future__ import annotations

from math import cos, sin


def sinusoidal_encoding(
    position:int,
    dimension:int,
) -> list[float]:
    """
    Original Transformer positional encoding.

    PE(pos,2i)

        sin(pos / 10000^(2i/d))


    PE(pos,2i+1)

        cos(pos / 10000^(2i/d))
    """

    result=[]


    for i in range(dimension):

        exponent = (
            2*(i//2)
            /
            dimension
        )

        denominator = (
            10000 ** exponent
        )

        angle = (
            position /
            denominator
        )

        if i % 2 == 0:

            result.append(
                sin(angle)
            )

        else:

            result.append(
                cos(angle)
            )


    return result


def add_position(
    embedding:list[float],
    position_encoding:list[float],
):

    if len(embedding)!=len(
        position_encoding
    ):
        raise ValueError(
            "Dimensions differ."
        )

    return [
        x+y
        for x,y
        in zip(
            embedding,
            position_encoding,
            strict=True,
        )
    ]


def rotate_pair(
    x1:float,
    x2:float,
    theta:float,
):

    """
    Rotary embedding primitive.

    Rotation matrix:

        cosθ -sinθ
        sinθ  cosθ
    """

    return (
        x1*cos(theta)-x2*sin(theta),
        x1*sin(theta)+x2*cos(theta),
    )