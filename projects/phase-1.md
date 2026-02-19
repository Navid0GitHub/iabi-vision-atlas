# Phase 1 - Full Project Explanation

Phase 1 focuses on implementing and comparing three classical medical image segmentation methods:

1. `K-Means`
2. `Region Growing`
3. `SLIC Superpixel`

The main goal was to understand where each method performs well, where it fails, and how parameter tuning affects final segmentation quality.

## 1) K-Means Segmentation

### What was implemented

- Loaded `TCruzi1.png`
- Converted color space from BGR to RGB
- Applied Gaussian blur for noise reduction
- Implemented K-Means from scratch (not a built-in clustering call)
- Compared outputs for `k = 2, 3, 4, 10, 20`

### Practical findings

- Small `k` over-simplifies the image and merges meaningful structures
- Medium `k` (especially 3 and 4) gives a better balance
- Large `k` (for example 20) leads to over-segmentation

## 2) Region Growing Segmentation

### What was implemented

- Implemented BFS-based region growing from a seed point
- Used `L1` distance as the similarity criterion
- Tested on both `TCruzi1.png` and `mri_brain.png`
- Used threshold value 10 as the baseline setting

### Practical findings

- The method is highly sensitive to seed selection
- Low threshold under-segments
- High threshold over-expands the region
- Strong for target-region extraction, but not ideal for full multi-class image partitioning

## 3) SLIC Superpixel

### What was implemented

- Applied SLIC on CT images (`CT001_146.png`, `CT001_112.png`)
- Tested `n_segments` values: 50, 100, 200, 500
- Evaluated low and high `compactness` settings

### Practical findings

- Higher `n_segments` preserves more local detail
- Lower `compactness` follows natural boundaries better
- Higher `compactness` creates cleaner shapes but may miss true edges

## Final Comparison

- `K-Means`: good for global color/intensity partitioning
- `Region Growing`: good for targeted extraction from seeds
- `SLIC`: good as a preprocessing step for downstream analysis

## Important Phase 1 Files

- Notebooks: `phase-1/notebooks`
- Output images: `phase-1/outputs`
- Markdown report: `phase-1/report/PHASE1_Project_Report.md`
- Word report: `phase-1/report/Project_Report_Complete.docx`

## Phase 1 Takeaway

Phase 1 established a strong classical segmentation baseline, which directly supports and motivates the deep learning workflow in Phase 2.
