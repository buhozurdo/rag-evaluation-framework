"""Shared checks for numbers that enter through the public API."""

from __future__ import annotations

import math
import operator
from typing import Annotated, Any

from pydantic import BeforeValidator, Field


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("expected a number, got a boolean")
    return value


FiniteNumber = Annotated[float, BeforeValidator(_reject_bool), Field(allow_inf_nan=False)]
"""A float that is not NaN, infinite or a boolean."""

NonNegativeNumber = Annotated[FiniteNumber, Field(ge=0.0)]
UnitNumber = Annotated[FiniteNumber, Field(ge=0.0, le=1.0)]


def whole_number(value: Any, name: str, *, minimum: int) -> int:
    """Return ``value`` as an ``int``, or raise ``ValueError`` if it is below ``minimum``.

    Booleans and fractions are rejected. Integer types from other libraries are accepted.
    """
    try:
        number = None if isinstance(value, bool) else operator.index(value)
    except TypeError:
        number = None
    if number is None or number < minimum:
        expected = "a positive integer" if minimum == 1 else f"an integer >= {minimum}"
        raise ValueError(f"{name} must be {expected}, got {value!r}.")
    return number


def positive_int(value: Any, name: str) -> int:
    """Return ``value`` as an ``int`` of 1 or more, or raise ``ValueError``."""
    return whole_number(value, name, minimum=1)


def non_negative_number(value: Any, name: str) -> float:
    """Return ``value`` as a finite ``float`` of 0 or more, or raise ``ValueError``."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be >= 0 and finite, got {value!r}.")
    return float(value)


def unit_number(value: Any, name: str) -> float:
    """Return ``value`` as a ``float`` from 0 to 1, or raise ``ValueError``."""
    if isinstance(value, bool) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number from 0 to 1, got {value!r}.")
    return float(value)
