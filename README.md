# Computational Linear Algebra

A full pairwise distance matrix becomes expensive quickly. At 4,096 vectors, a single square Float64 matrix occupies 128 MiB, even if the task only requires five nearest neighbours per vector. This toolkit explores how to calculate exact distances and retrieve neighbours without retaining that entire matrix.

## Distance calculations and search

The NumPy implementation supports Euclidean, Manhattan and cosine distances, for either one matrix or two matrices with matching feature counts.

```python
from vector_distances import pairwise, nearest, distance_tiles

vectors = [[1, 2], [3, 4], [2, 1]]
distances = pairwise(vectors)
values, indices = nearest(vectors, k=1)

for rows, columns, tile in distance_tiles(
    vectors, block_size=2, reference_block_size=2
):
    print(rows, columns, tile)
```

| Function | Result |
| --- | --- |
| `pairwise` | Complete distance matrix, subject to an output-size guard |
| `distance_blocks` | Iterator over row blocks spanning the reference matrix |
| `distance_tiles` | Iterator over bounded query and reference slices |
| `nearest` | Sorted distances and indices for the requested neighbours |

The search examines every reference vector. Within each query block, it combines each new tile with the best candidates found so far, retaining only the requested number. Equal computed distances are ordered by reference index. Self-queries exclude the same row but retain other identical vectors; passing a separate reference matrix does not exclude matching row indices.

Euclidean distances accumulate differences using `numpy.hypot` instead of squaring them directly. Cosine normalisation scales each vector before calculating its norm, avoiding overflow and underflow during normalisation. Zero vectors are rejected for cosine distance, and unrepresentable distance results raise an error.

## Memory and performance

![Distance-array storage and measured search time for tiled, row-block and reference methods](docs/figures/tiled-benchmark.jpg)

The benchmark generates reproducible matrices with eight features and checks the five nearest neighbours against SciPy. Each timing is the median of three calls after a warm-up. The row-only comparison uses the same numerical distance kernel with stable sorting over the full reference width. The SciPy comparison uses a full `cdist` matrix and stable sorting.

| Vectors | Full matrix | 64-row block | 64 × 128 tile | Tiled search | Row-only search | SciPy + sort |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.5 MiB | 128 KiB | 64 KiB | 7.4 ms | 7.2 ms | 2.1 ms |
| 1,024 | 8 MiB | 512 KiB | 64 KiB | 118.3 ms | 129.2 ms | 46.0 ms |
| 2,048 | 32 MiB | 1024 KiB | 64 KiB | 477.4 ms | 555.8 ms | 205.2 ms |
| 4,096 | 128 MiB | 2048 KiB | 64 KiB | 1892.7 ms | 2170.8 ms | 902.9 ms |

For 4,096 vectors, one tile occupies 64 KiB rather than 2 MiB for a row-only block. The tiled search is around 12.8% faster than the row-only comparison on this runner, although SciPy with a full-matrix sort remains faster. These are machine-specific measurements, not general speed guarantees.

For N query vectors, M reference vectors and D features, exhaustive distance evaluation requires O(NMD) arithmetic. With query blocks of B rows and reference tiles of C rows, a distance tile requires O(BC) storage; candidate merging also uses O(B(C+k)) working storage and the returned neighbours require O(Nk). Input arrays and cosine normalisation require additional storage. Sorting candidates adds work beyond distance evaluation. The table measures individual distance-array sizes, not total allocations or peak process memory.

## Numerical verification

All benchmark neighbour indices agree with the SciPy reference, and the maximum absolute distance error across the generated matrices is 8.88 × 10⁻¹⁶. On the supplied 25-vector numerical dataset, the largest absolute errors are:

| Metric | Maximum absolute error |
| --- | ---: |
| Euclidean | 7.11 × 10⁻¹⁵ |
| Manhattan | 0 |
| Cosine | 3.33 × 10⁻¹⁶ |

The eleven automated tests cover rectangular matrices, all three metrics, tile coverage, ties across tile boundaries, self-query behaviour, non-contiguous inputs, invalid parameters and extreme magnitudes. Computations are subject to Float64 rounding; nearly equal mathematical distances may differ at floating-point precision.

## Run locally

Using Python 3.11:

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_vector_distances
python benchmark.py
```

The benchmark writes `results/benchmark.json` and `results/tiled_benchmark.png`. The [recorded benchmark summary](docs/benchmark-summary.json) contains full precision measurements and the execution environment. All generated benchmark matrices use a fixed random seed. The supplied numerical dataset is used solely for numerical reference validation, not health assessment.

This toolkit is intended for transparent numerical experiments and exact searches with controlled distance-array sizes. It is not an approximate index or a replacement for optimised compiled distance libraries.
