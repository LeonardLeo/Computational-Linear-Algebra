# Computational Linear Algebra

A numerical toolkit for pairwise distances and nearest-neighbour queries, with reference validation against SciPy. The implementation supports Euclidean, Manhattan and cosine distance, cross-matrix comparisons and deterministic handling of ties.

```python
from vector_distances import pairwise, nearest
matrix = [[1, 2], [3, 4], [2, 1]]
distances = pairwise(matrix)
values, indices = nearest(matrix, k=1)
```

Use `distance_blocks` to process one block of rows at a time. Euclidean and Manhattan distance accumulate one feature at a time rather than allocate a three-dimensional difference array; cosine distance normalises each vector. Full output has quadratic storage, so the full matrix API enforces an output-size guard. Nearest-neighbour search retains only the requested neighbours per row but still computes all pairwise distances. It excludes the same row for self-queries, not other identical rows. Cosine distance rejects zero vectors. These are exact numerical methods, not approximate search indexes.

## Reproduce

```bash
pip install -r requirements-analysis.txt
python -m unittest -v test_vector_distances
python benchmark.py
```

The benchmark compares the three distance metrics on the supplied 25-row numerical dataset and checks generated matrices with 100–2,000 vectors against SciPy. It records numerical error, timing and distance-array storage estimates. The storage estimates are not process peak-memory measurements, and benchmark timings depend on hardware. The generated report contains no individual source records. The source data is used only for numerical evaluation, not health assessment.

## Verified numerical results

The [original-data and benchmark run](https://github.com/LeonardLeo/Computational-Linear-Algebra/actions/runs/47788336671) passed five tests. On the 25 supplied vectors, Euclidean and Manhattan distances matched SciPy exactly, and cosine distance differed by at most 2.22 × 10⁻¹⁶. Generated Euclidean matrices up to 2,000 vectors also matched the reference, including all three nearest-neighbour indices.

| Vectors | Full matrix storage | 64-row distance block storage |
| ---: | ---: | ---: |
| 100 | 80,000 bytes | 51,200 bytes |
| 500 | 2,000,000 bytes | 256,000 bytes |
| 1,000 | 8,000,000 bytes | 512,000 bytes |
| 2,000 | 32,000,000 bytes | 1,024,000 bytes |

The full implementation was slower than SciPy in the recorded runner benchmark; the toolkit's primary advantages are transparency and blockwise consumption rather than superior raw speed. Array sizes exclude temporary allocations. Full matrix assembly retains quadratic storage; use the iterator or nearest-neighbour interface when full output is unnecessary.

## Generated figures

![distance storage](docs/figures/distance_storage.jpg)
