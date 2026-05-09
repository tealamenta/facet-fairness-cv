"""Dataset-level bias metrics computed prior to any model training.

This module quantifies the *structural* bias of a labeled dataset along
sensitive attributes. It addresses three complementary questions:

1. **Representation parity**: are protected groups equally represented?
   We report the absolute and relative gap between the majority and
   minority group on the sensitive attribute (default: ``race``).
2. **Inequality concentration**: how concentrated is the imbalance?
   We use the Gini coefficient on raw group counts; a value of 0
   indicates perfect parity, while 1 indicates total concentration.
3. **Intersectional disparity**: are some intersections of attributes
   under-represented to a degree that prevents reliable per-cell
   estimation? We report the count of the rarest non-empty cell, the
   count of the largest cell, and their ratio.

References:
    Buolamwini, J., and Gebru, T. (2018). Gender Shades: Intersectional
    Accuracy Disparities in Commercial Gender Classification. FAT*.
    Karkkainen, K., and Joo, J. (2021). FairFace: Face Attribute Dataset
    for Balanced Race, Gender, and Age for Bias Measurement and
    Mitigation. WACV.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


# An intersectional report only makes sense with at least two attributes.
_MIN_ATTRS_FOR_INTERSECTION: int = 2


@dataclass(frozen=True, slots=True)
class GroupRepresentation:
    """Per-group counts and ratios on a single attribute.

    Attributes:
        counts: Mapping ``label_id -> count``.
        ratios: Mapping ``label_id -> count / total``.
        total: Total number of samples.
        attribute: Name of the attribute (e.g. ``"race"``).
    """

    counts: dict[int, int]
    ratios: dict[int, float]
    total: int
    attribute: str

    @property
    def max_ratio(self) -> float:
        """Return the largest per-group ratio."""
        return max(self.ratios.values()) if self.ratios else 0.0

    @property
    def min_ratio(self) -> float:
        """Return the smallest per-group ratio."""
        return min(self.ratios.values()) if self.ratios else 0.0

    @property
    def representation_gap(self) -> float:
        """Return ``max_ratio - min_ratio`` on the attribute.

        A value of 0 indicates perfect parity. The theoretical maximum
        for ``k`` groups is ``1 - 1/k``, achieved when one group holds
        all samples.
        """
        return self.max_ratio - self.min_ratio


@dataclass(frozen=True, slots=True)
class IntersectionalReport:
    """Statistics on the joint distribution of two or more attributes.

    Attributes:
        counts: Mapping ``cell_key -> count`` where ``cell_key`` is a
            tuple of label ids (e.g. ``(race, gender, age)``).
        attributes: Names of the attributes in the order matching
            ``cell_key``.
        n_cells_observed: Number of non-empty cells.
        n_cells_total: Theoretical number of cells (product of
            cardinalities). A small ratio
            ``n_cells_observed / n_cells_total`` signals structural
            voids in the data.
    """

    counts: dict[tuple[int, ...], int]
    attributes: tuple[str, ...]
    n_cells_observed: int
    n_cells_total: int

    @property
    def min_cell_count(self) -> int:
        """Return the smallest observed cell count (>=1)."""
        return min(self.counts.values()) if self.counts else 0

    @property
    def max_cell_count(self) -> int:
        """Return the largest observed cell count."""
        return max(self.counts.values()) if self.counts else 0

    @property
    def disparity_ratio(self) -> float:
        """Return ``max_cell_count / min_cell_count``.

        A value of 1 means perfect intersectional balance; large values
        signal that some sub-population is critically under-represented.
        """
        if self.min_cell_count == 0:
            return float("inf")
        return self.max_cell_count / self.min_cell_count

    @property
    def coverage(self) -> float:
        """Return the fraction of the cartesian product that is observed."""
        if self.n_cells_total == 0:
            return 0.0
        return self.n_cells_observed / self.n_cells_total


@dataclass(frozen=True, slots=True)
class DatasetBiasReport:
    """Top-level container aggregating dataset-level bias metrics.

    Attributes:
        per_attribute: Per-attribute :class:`GroupRepresentation` reports.
        intersectional: Optional intersectional report.
        gini_per_attribute: Per-attribute Gini coefficient on raw counts.
        n_samples: Total number of samples examined.
    """

    per_attribute: dict[str, GroupRepresentation]
    intersectional: IntersectionalReport | None
    gini_per_attribute: dict[str, float]
    n_samples: int = field(default=0)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of the report."""
        return {
            "n_samples": self.n_samples,
            "per_attribute": {name: asdict(rep) for name, rep in self.per_attribute.items()},
            "gini_per_attribute": dict(self.gini_per_attribute),
            "intersectional": (
                {
                    "attributes": list(self.intersectional.attributes),
                    "n_cells_observed": self.intersectional.n_cells_observed,
                    "n_cells_total": self.intersectional.n_cells_total,
                    "coverage": self.intersectional.coverage,
                    "min_cell_count": self.intersectional.min_cell_count,
                    "max_cell_count": self.intersectional.max_cell_count,
                    "disparity_ratio": self.intersectional.disparity_ratio,
                    "counts": {
                        ",".join(map(str, key)): count
                        for key, count in self.intersectional.counts.items()
                    },
                }
                if self.intersectional is not None
                else None
            ),
        }


def group_representation(labels: Sequence[int], *, attribute: str) -> GroupRepresentation:
    """Compute per-group counts and ratios on a single attribute.

    Args:
        labels: Per-sample integer labels of the attribute.
        attribute: Human-readable name of the attribute (e.g. ``"race"``).

    Returns:
        A :class:`GroupRepresentation` summarising the empirical
        distribution.

    Raises:
        ValueError: If ``labels`` is empty.
    """
    if len(labels) == 0:
        msg = "labels is empty; cannot compute representation."
        raise ValueError(msg)

    counter = Counter(int(label) for label in labels)
    total = sum(counter.values())
    return GroupRepresentation(
        counts=dict(counter),
        ratios={k: c / total for k, c in counter.items()},
        total=total,
        attribute=attribute,
    )


def gini_coefficient(counts: Sequence[int]) -> float:
    """Return the Gini coefficient of a non-negative count vector.

    The Gini coefficient measures inequality: 0 means perfect parity
    (all groups equally represented), 1 means total concentration
    (one group holds everything).

    Args:
        counts: Non-negative per-group counts.

    Returns:
        The Gini coefficient in ``[0, 1]``. Returns 0 if all counts
        are 0 or there is a single group.

    Raises:
        ValueError: If any count is negative.
    """
    arr = np.asarray(counts, dtype=np.float64)
    if (arr < 0).any():
        msg = "counts must be non-negative."
        raise ValueError(msg)
    if arr.size <= 1 or arr.sum() == 0:
        return 0.0

    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    cumulative = np.cumsum(sorted_arr)
    # Gini = (n + 1 - 2 * sum_{i=1}^{n} (n+1-i) * x_i / sum(x_i)) / n
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * sorted_arr) / cumulative[-1] - (n + 1.0)) / n)


def intersectional_report(
    labels_per_attribute: dict[str, Sequence[int]],
    cardinalities: dict[str, int],
) -> IntersectionalReport:
    """Compute intersectional cell counts on multiple attributes.

    Args:
        labels_per_attribute: Mapping ``attribute_name -> per-sample labels``.
            All sequences must have the same length.
        cardinalities: Mapping ``attribute_name -> number of distinct
            classes`` (used to compute the theoretical cell count).

    Returns:
        An :class:`IntersectionalReport`.

    Raises:
        ValueError: If sequences have inconsistent lengths or attributes
            in ``labels_per_attribute`` and ``cardinalities`` differ.
    """
    if set(labels_per_attribute.keys()) != set(cardinalities.keys()):
        msg = (
            f"labels_per_attribute keys {sorted(labels_per_attribute)} differ "
            f"from cardinalities keys {sorted(cardinalities)}."
        )
        raise ValueError(msg)

    attributes = tuple(sorted(labels_per_attribute.keys()))
    sequences = [labels_per_attribute[a] for a in attributes]
    lengths = {len(seq) for seq in sequences}
    if len(lengths) != 1:
        msg = f"label sequences must have the same length, got {lengths}."
        raise ValueError(msg)

    n = next(iter(lengths))
    counter: Counter[tuple[int, ...]] = Counter()
    for i in range(n):
        key = tuple(int(seq[i]) for seq in sequences)
        counter[key] += 1

    n_cells_total = 1
    for attr in attributes:
        n_cells_total *= cardinalities[attr]

    return IntersectionalReport(
        counts=dict(counter),
        attributes=attributes,
        n_cells_observed=len(counter),
        n_cells_total=n_cells_total,
    )


def build_dataset_bias_report(
    labels_per_attribute: dict[str, Sequence[int]],
    cardinalities: dict[str, int],
) -> DatasetBiasReport:
    """Build a complete :class:`DatasetBiasReport` in one call.

    Args:
        labels_per_attribute: Mapping ``attribute_name -> per-sample labels``.
        cardinalities: Mapping ``attribute_name -> number of distinct classes``.

    Returns:
        A populated :class:`DatasetBiasReport`.

    Raises:
        ValueError: If inputs are inconsistent (see helpers).
    """
    per_attribute: dict[str, GroupRepresentation] = {}
    gini_per_attribute: dict[str, float] = {}
    n_samples = 0
    for attr, labels in labels_per_attribute.items():
        rep = group_representation(labels, attribute=attr)
        per_attribute[attr] = rep
        gini_per_attribute[attr] = gini_coefficient(list(rep.counts.values()))
        n_samples = max(n_samples, rep.total)

    intersectional = (
        intersectional_report(labels_per_attribute, cardinalities)
        if len(labels_per_attribute) >= _MIN_ATTRS_FOR_INTERSECTION
        else None
    )

    return DatasetBiasReport(
        per_attribute=per_attribute,
        intersectional=intersectional,
        gini_per_attribute=gini_per_attribute,
        n_samples=n_samples,
    )
