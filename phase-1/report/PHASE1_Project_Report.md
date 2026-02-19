# Intelligent Analysis of Biomedical Images
# Phase 1 - Comprehensive Segmentation Report

---

## Introduction

This report presents the three main parts of Phase 1:

1. **K-Means Segmentation**
2. **Region Growing Segmentation**
3. **SLIC Superpixel Segmentation**

The objective is to provide a clear, step-by-step explanation of implementation details, major parameter settings, and practical findings for each method.

---

## 1. Project Overview

Phase 1 uses three different segmentation approaches:

1. **K-Means**: pixel clustering based on similarity
2. **Region Growing**: expansion of a region from a seed point
3. **SLIC**: superpixel generation using color and spatial information

These methods differ in assumptions, inputs, and outputs, and together they provide a strong baseline understanding of classical image segmentation.

---

## 2. Part 1: K-Means Segmentation

### 2.1 Main Idea

K-Means is an **unsupervised** algorithm that partitions pixels into `k` clusters.
In this project, the algorithm was implemented from scratch.

### 2.2 Pipeline

1. Load `TCruzi1.png`
2. Convert image from BGR to RGB
3. Apply Gaussian blur to reduce noise
4. Run K-Means for multiple values of `k`
5. Compare segmentation outputs and elbow behavior (SSE trend)

### 2.3 Settings

- `k = 2, 3, 4, 10, 20`
- Convergence criterion based on centroid change
- Fixed random seed for reproducibility

### Part 1 Analysis

1. Small `k` (for example 2) over-simplifies the image and merges structures.
2. Medium `k` (3 or 4) gives a better balance between simplicity and detail.
3. Large `k` (for example 20) causes over-segmentation.
4. Larger `k` generally increases computation cost.

---

## 3. Part 2: Region Growing Segmentation

### 3.1 Main Idea

Region Growing starts from a **seed** and expands by visiting neighboring pixels with **BFS**.
Similarity is measured by `L1` distance to the reference seed value.

### 3.2 Pipeline

1. Select seed point
2. Add seed to BFS queue
3. Explore 4-connected neighbors
4. Add similar pixels to the region
5. Build the region mask and inspect the result

### 3.3 Settings

- `TCruzi1.png` with selected seed points
- `mri_brain.png` with seed range `(100, 200)`
- Similarity threshold: `10`

### Part 2 Analysis

1. Output is highly sensitive to seed location.
2. Threshold selection is critical for controlled region expansion.
3. For MRI grayscale images, similarity is intensity-based.
4. Region Growing is strong for target-region extraction, but not ideal for full multi-class segmentation.

---

## 4. Part 3: SLIC Superpixel Segmentation

### 4.1 Main Idea

SLIC generates superpixels by clustering in joint color-spatial space.
In this phase, `slic()` from `skimage` is used.

### 4.2 Pipeline

1. Load CT images (`CT001_146.png`, `CT001_112.png`)
2. Run SLIC with different `n_segments`
3. Study the effect of `compactness`
4. Compare output quality across both images

### 4.3 Settings

- `n_segments = 50, 100, 200, 500`
- Multiple `compactness` values

### Part 3 Analysis

1. Increasing `n_segments` preserves finer detail.
2. Lower `compactness` follows natural boundaries better.
3. Higher `compactness` yields cleaner shapes but can miss true edges.
4. SLIC is effective as a preprocessing step for downstream pipelines.

---

## 5. Final Method Comparison

| Method | Approach Type | Main Dependency | Output |
|---|---|---|---|
| K-Means | Global clustering | `k` and initialization | `k`-class clustered image |
| Region Growing | Seed-based expansion | seed and threshold | homogeneous target region |
| SLIC | Color-spatial superpixels | `n_segments` and `compactness` | connected superpixel labels |

### Short Comparison Summary

1. K-Means is effective for global class-style partitioning.
2. Region Growing is effective for targeted extraction from seeds.
3. SLIC is effective for generating meaningful local units before advanced processing.

---

## 6. Conclusion

Phase 1 delivered:

1. Implementation and evaluation of three important segmentation methods
2. Clear functional and conceptual comparisons
3. Identification of strengths and limitations of each method
4. A practical foundation for selecting methods in biomedical image workflows

### Key Takeaways

- No single segmentation method is best for all images.
- Parameter tuning strongly impacts result quality.
- Combining classical methods can provide strong preprocessing for more advanced models.
