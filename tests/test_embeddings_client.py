"""
Tests for EmbeddingsClient.cosine_similarity.

Cosine similarity measures the angle between two vectors, ignoring their
length:

    cos(theta) = (A . B) / (|A| * |B|)

It is the single most important calculation in this project - every
retrieval decision comes down to its output - and it is also the easiest
thing here to test properly, because it is a pure function: no network, no
files, no state. The same inputs always produce the same number.

Interpreting the result:

    1.0   same direction        (identical meaning)
    0.0   perpendicular         (unrelated)
   -1.0   opposite direction    (opposing meaning)

Run with:
    py -m pytest
    py -m pytest --cov=embeddings_client --cov-report=term-missing
"""

import math
import os
import sys

import pytest

# The tests live in tests/, but the modules under test are in the project
# root, so the root has to be importable. Doing it here rather than relying
# on how pytest was invoked means `py -m pytest` works from any directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedding_cache import EmbeddingCache          # noqa: E402
from embeddings_client import EmbeddingsClient      # noqa: E402


@pytest.fixture
def client():
    """An EmbeddingsClient with its cache disabled.

    cosine_similarity is pure arithmetic and touches neither the cache nor
    the network, but constructing a client normally opens the on-disk cache
    file. Disabling it keeps these tests from reading or writing anything -
    a unit test that touches the filesystem is a unit test that can fail for
    reasons unrelated to the code it is testing.
    """
    return EmbeddingsClient(cache=EmbeddingCache(path="unused", enabled=False))


# --- the three required scenarios ----------------------------------------

def test_identical_vectors_return_one(client):
    """Identical vectors point the same way, so similarity is exactly 1."""
    vector = [1.0, 2.0, 3.0]

    assert client.cosine_similarity(vector, vector) == pytest.approx(1.0)


def test_different_vectors_return_value_between_zero_and_one(client):
    """Vectors that partly agree score strictly between 0 and 1.

    This is the case real retrieval lives in: a stored chunk is never
    word-for-word identical to the question, nor completely unrelated.
    """
    score = client.cosine_similarity([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])

    # (1*3 + 2*2 + 3*1) / (sqrt(14) * sqrt(14)) = 10/14
    assert score == pytest.approx(10 / 14)
    assert 0.0 < score < 1.0


def test_orthogonal_vectors_return_zero(client):
    """Perpendicular vectors share no direction at all, so similarity is 0."""
    assert client.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


# --- further properties of the formula ------------------------------------

def test_opposite_vectors_return_minus_one(client):
    """Reversed vectors give -1, the lower bound of the range."""
    assert client.cosine_similarity([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)


def test_result_ignores_magnitude(client):
    """Scaling a vector must not change the score.

    This is the property that makes cosine similarity the right choice for
    text: a long document and a short question can express the same idea,
    and length should not be mistaken for relevance. Dividing by both
    magnitudes is what removes it.
    """
    original = client.cosine_similarity([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    scaled = client.cosine_similarity([1.0, 2.0, 3.0], [400.0, 500.0, 600.0])

    assert original == pytest.approx(scaled)


def test_symmetric(client):
    """Order of arguments must not matter: the angle between A and B is the
    same as the angle between B and A."""
    a, b = [0.5, 1.5, -2.0], [1.0, 0.0, 3.0]

    assert client.cosine_similarity(a, b) == pytest.approx(client.cosine_similarity(b, a))


def test_negative_components_are_handled(client):
    """Real embeddings contain negative numbers, so they must work.

    A test using only positive values would pass even if the implementation
    wrongly took absolute values somewhere.
    """
    score = client.cosine_similarity([1.0, -1.0], [1.0, 1.0])

    assert score == pytest.approx(0.0)


def test_result_always_within_minus_one_and_one(client):
    """The mathematical range is [-1, 1]; nothing may fall outside it."""
    pairs = [
        ([1.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.0], [-1.0, 0.0]),
        ([3.0, -4.0, 5.0], [-2.0, 7.0, 0.5]),
        ([0.1, 0.2, 0.3], [0.3, 0.2, 0.1]),
    ]

    for a, b in pairs:
        score = client.cosine_similarity(a, b)
        assert -1.0 <= score <= 1.0, f"{score} out of range for {a}, {b}"


def test_realistic_high_dimensional_vectors(client):
    """The real model produces 1024-dimensional vectors, not 2- or 3-D ones.

    Guards against anything that only works for short inputs, and checks
    that a near-identical vector still scores very high - which is what the
    0.5 retrieval threshold depends on.
    """
    base = [math.sin(i) for i in range(1024)]
    nearly_the_same = [value + 0.001 for value in base]

    assert client.cosine_similarity(base, base) == pytest.approx(1.0)
    assert client.cosine_similarity(base, nearly_the_same) > 0.99


def test_known_value_against_hand_calculation(client):
    """One case computed by hand, so the test does not just mirror the code.

        A = [3, 4]          |A| = 5
        B = [4, 3]          |B| = 5
        A . B = 12 + 12 = 24
        cos   = 24 / 25 = 0.96
    """
    assert client.cosine_similarity([3.0, 4.0], [4.0, 3.0]) == pytest.approx(0.96)
