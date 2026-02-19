# IABI Vision Atlas

This repository is a clean, unified version of the **Intelligent Analysis of Biomedical Images** course project, including both phases:

- `Phase 1`: Classical image segmentation (K-Means, Region Growing, SLIC)
- `Phase 2`: Deep learning on MNIST (MLP and CNN with hyperparameter analysis)

## Project Structure

```text
iabi-vision-atlas/
|-- phase-1/
|   |-- code/
|   |-- notebooks/
|   |-- outputs/
|   `-- report/
|-- phase-2/
|   |-- notebooks/
|   |-- outputs/
|   |-- report/
|   `-- colab-screenshots/
`-- projects/
    |-- phase-1.md
    `-- phase-2.md
```

## Phase Overview

### Phase 1 (Segmentation)

- K-Means implementation and analysis across multiple `k` values
- Region Growing segmentation with seed and threshold sensitivity analysis
- SLIC superpixel generation with `n_segments` and `compactness` comparisons
- Full report: `phase-1/report/PHASE1_Project_Report.md`

### Phase 2 (MLP + CNN)

- MLP experiments:
  - weight initialization
  - batch size
  - hidden layer width
  - learning rate
  - L2 regularization and early stopping
- CNN experiments:
  - activation function comparison
  - architecture comparison (Table-1 vs Table-2 style)
- Output figures: `phase-2/outputs`
- Final report: `phase-2/report/Project_Phase2_Report.docx`
- Colab execution evidence: `phase-2/colab-screenshots` (52 screenshots)

## Suggested Reading Path

1. Start with `projects/phase-1.md`.
2. Continue with `projects/phase-2.md`.
3. Use notebooks and reports in each phase for full implementation details.

## Key Results

- Best MLP test accuracy (early stopping): **92.50%**
- CNN baseline test accuracy: **97.73%**
- CNN alternative architecture test accuracy: **98.12%**

## Author

- Navid Bagherian
