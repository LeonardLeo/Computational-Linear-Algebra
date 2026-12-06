# Mathematics and Statistics for Data Analysis – Coursework 1

An applied linear algebra exercise from the MSc Applied Data Science programme at the University of Buckingham. The Python component investigates distances between vectors in a small tabular dataset and records the nearest and farthest relationships.

## Computational work

[Coursework_1.py](Coursework_1.py) implements pairwise Euclidean distance calculations, with options for comparing rows or columns of a matrix and recording minimum and maximum distances. The script constructs data matrices from `blood_p.csv`, exports distance matrices and summarises gender pairs in the extrema analysis.

The mathematical work is supported by the submitted report, handwritten solutions, code snippets and generated CSV matrices. These are historical coursework outputs.

## Files

| Path | Purpose |
| --- | --- |
| `Coursework_1.py` | Original NumPy and pandas implementation |
| `blood_p.csv` | Supplied exercise data |
| `generated_data/` | Recorded matrices and extrema summaries |
| `2315774_coursework_1-Q7/` | Submitted matrix outputs |
| `solutions/` | Handwritten mathematical workings |

## Reproduction and improvement

The original script uses NumPy and pandas and expects to run from this directory. A modern reusable version would compute distances in vectorised or chunked form, test symmetry and zero diagonals, define how ties are handled and compare results against SciPy. It would keep the original coursework outputs separate from newly generated results.

This archive contains academic material and data supplied for an exercise. It is not a clinical tool or a general-purpose package release.
