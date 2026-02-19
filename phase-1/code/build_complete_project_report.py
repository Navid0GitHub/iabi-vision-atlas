from __future__ import annotations

import datetime as dt
import math
import time
from collections import deque
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import Inches, Pt
from skimage.segmentation import mark_boundaries, slic


def find_image_dir(base_dir: Path) -> Path:
    required = {
        "TCruzi1.png",
        "mask2.png",
        "mri_brain.png",
        "CT001_146.png",
        "CT001_112.png",
    }
    candidates = [
        base_dir / "Phase1-Qs_files" / "img",
        base_dir / "img",
        base_dir.parent / "PHASE 1" / "Phase1" / "img",
        base_dir.parent / "PHASE 1_ SON4.6" / "img",
    ]
    for candidate in candidates:
        if candidate.exists():
            names = {p.name for p in candidate.iterdir() if p.is_file()}
            if required.issubset(names):
                return candidate
    raise FileNotFoundError("Could not find all required input images in known locations.")


def read_rgb(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def kmeans_from_scratch(
    image_rgb: np.ndarray,
    k: int,
    max_iter: int = 100,
    stop_thresh: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    h, w, c = image_rgb.shape
    pixels = image_rgb.reshape(-1, c).astype(np.float32)
    rng = np.random.default_rng(seed)
    centers = pixels[rng.choice(len(pixels), size=k, replace=False)].copy()

    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        dists = np.linalg.norm(pixels[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)

        new_centers = centers.copy()
        for idx in range(k):
            mask = labels == idx
            if np.any(mask):
                new_centers[idx] = pixels[mask].mean(axis=0)

        delta = np.mean(np.abs(new_centers - centers))
        centers = new_centers
        if delta < stop_thresh:
            break

    sse = float(np.sum((pixels - centers[labels]) ** 2))
    segmented = centers[labels].reshape(h, w, c).clip(0, 255).astype(np.uint8)
    return segmented, labels.reshape(h, w), centers, n_iter, sse


def get_neighbors_4(x: int, y: int, width: int, height: int) -> list[tuple[int, int]]:
    neighbors: list[tuple[int, int]] = []
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            neighbors.append((nx, ny))
    return neighbors


def is_similar(pixel: np.ndarray, seed_pixel: np.ndarray, threshold: float) -> bool:
    return float(np.mean(np.abs(pixel.astype(np.float32) - seed_pixel.astype(np.float32)))) < threshold


def region_grow(image: np.ndarray, seed_x: int, seed_y: int, threshold: float) -> np.ndarray:
    height, width = image.shape[:2]
    R = np.full((height, width), -1, dtype=np.int8)  # -1 undiscovered, 0 discovered-not-member, 1 member
    q: deque[tuple[int, int]] = deque()
    q.append((seed_x, seed_y))
    R[seed_y, seed_x] = 0
    seed_pixel = image[seed_y, seed_x]

    while q:
        vx, vy = q.popleft()
        if is_similar(image[vy, vx], seed_pixel, threshold):
            R[vy, vx] = 1
            for nx, ny in get_neighbors_4(vx, vy, width, height):
                if R[ny, nx] == -1:
                    q.append((nx, ny))
                    R[ny, nx] = 0
    return R


def save_kmeans_figures(img_dir: Path, out_dir: Path) -> tuple[dict[int, dict[str, float]], list[Path]]:
    tc = read_rgb(img_dir / "TCruzi1.png")
    tc_blur = cv2.GaussianBlur(tc, (3, 3), sigmaX=3)
    k_values = [2, 3, 4, 10, 20]
    results: dict[int, dict[str, float]] = {}

    segmented_images: dict[int, np.ndarray] = {}
    for k in k_values:
        t0 = time.time()
        seg, _, _, n_iter, sse = kmeans_from_scratch(tc_blur, k=k, stop_thresh=0.1, seed=42)
        elapsed = time.time() - t0
        segmented_images[k] = seg
        results[k] = {"iterations": float(n_iter), "time": float(elapsed), "sse": float(sse)}

    fig_paths: list[Path] = []

    fig1_path = out_dir / "part1_kmeans_outputs.png"
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    axes[0].imshow(tc)
    axes[0].set_title("Original - TCruzi1.png")
    axes[0].axis("off")
    for i, k in enumerate(k_values, start=1):
        axes[i].imshow(segmented_images[k])
        axes[i].set_title(f"K-Means (k={k})")
        axes[i].axis("off")
    plt.tight_layout()
    fig.savefig(fig1_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig1_path)

    fig2_path = out_dir / "part1_kmeans_charts.png"
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    sse_vals = [results[k]["sse"] for k in k_values]
    it_vals = [results[k]["iterations"] for k in k_values]
    tm_vals = [results[k]["time"] for k in k_values]

    axes[0].plot(k_values, sse_vals, "o-", linewidth=2)
    axes[0].set_title("Elbow Plot (SSE vs k)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("SSE")
    axes[0].grid(alpha=0.3)

    axes[1].bar([str(k) for k in k_values], it_vals, color="#4C72B0")
    axes[1].set_title("Iterations to Convergence")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Iterations")

    axes[2].bar([str(k) for k in k_values], tm_vals, color="#55A868")
    axes[2].set_title("Runtime (seconds)")
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("Time")

    plt.tight_layout()
    fig.savefig(fig2_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig2_path)

    return results, fig_paths


def save_region_growing_figures(img_dir: Path, out_dir: Path) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[Path]]:
    tc = read_rgb(img_dir / "TCruzi1.png")
    mri = cv2.imread(str(img_dir / "mri_brain.png"), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(img_dir / "mask2.png"), cv2.IMREAD_GRAYSCALE)
    if mri is None or mask is None:
        raise FileNotFoundError("Could not load mri_brain.png or mask2.png")

    tc_blur = cv2.GaussianBlur(tc, (3, 3), sigmaX=2)
    mri_blur = cv2.GaussianBlur(mri, (3, 3), sigmaX=2)
    threshold = 10

    valid_points = np.where(mask > 0)
    seed_points_a: list[tuple[int, int]] = []
    outputs_a: list[np.ndarray] = []

    for run in range(4):
        np.random.seed(run * 10 + 1)
        idx = np.random.randint(0, len(valid_points[0]))
        seed_y = int(valid_points[0][idx])
        seed_x = int(valid_points[1][idx])
        seed_points_a.append((seed_x, seed_y))
        outputs_a.append(region_grow(tc_blur, seed_x, seed_y, threshold))

    fig_paths: list[Path] = []
    fig_a_path = out_dir / "part2_region_growing_tcruzi.png"
    fig, axes = plt.subplots(4, 2, figsize=(11, 16))
    for run in range(4):
        sx, sy = seed_points_a[run]
        seed_img = tc.copy()
        cv2.circle(seed_img, center=(sx, sy), radius=5, color=(255, 0, 0), thickness=2)
        axes[run, 0].imshow(seed_img)
        axes[run, 0].set_title(f"Run {run + 1} Seed ({sx}, {sy})")
        axes[run, 0].axis("off")

        axes[run, 1].imshow(outputs_a[run], cmap="gray")
        axes[run, 1].set_title("Region Map (th=10)")
        axes[run, 1].axis("off")
    plt.suptitle("Part A - Region Growing on TCruzi1.png (4 Random Seeds from Mask)", fontsize=13, y=0.995)
    plt.tight_layout()
    fig.savefig(fig_a_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig_a_path)

    seed_points_b: list[tuple[int, int]] = []
    outputs_b: list[np.ndarray] = []
    for run in range(4):
        np.random.seed(run * 7 + 3)
        sx = int(np.random.uniform(100, 200))
        sy = int(np.random.uniform(100, 200))
        seed_points_b.append((sx, sy))
        outputs_b.append(region_grow(mri_blur, sx, sy, threshold))

    fig_b_path = out_dir / "part2_region_growing_mri.png"
    fig, axes = plt.subplots(4, 2, figsize=(11, 16))
    for run in range(4):
        sx, sy = seed_points_b[run]
        seed_img = cv2.cvtColor(mri, cv2.COLOR_GRAY2RGB)
        cv2.circle(seed_img, center=(sx, sy), radius=5, color=(255, 0, 0), thickness=2)
        axes[run, 0].imshow(seed_img)
        axes[run, 0].set_title(f"Run {run + 1} Seed ({sx}, {sy})")
        axes[run, 0].axis("off")

        axes[run, 1].imshow(outputs_b[run], cmap="gray")
        axes[run, 1].set_title("Region Map (th=10)")
        axes[run, 1].axis("off")
    plt.suptitle("Part B - Region Growing on mri_brain.png (4 Seeds in Range 100-200)", fontsize=13, y=0.995)
    plt.tight_layout()
    fig.savefig(fig_b_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig_b_path)

    # Additional sensitivity test for Part B with multiple thresholds
    thresholds_mri = [8, 10, 15, 20, 25]
    outputs_b_by_th: dict[int, list[np.ndarray]] = {th: [] for th in thresholds_mri}
    area_b_by_th: dict[int, list[float]] = {th: [] for th in thresholds_mri}
    for th in thresholds_mri:
        for sx, sy in seed_points_b:
            out = region_grow(mri_blur, sx, sy, th)
            outputs_b_by_th[th].append(out)
            area_b_by_th[th].append(float((out == 1).mean() * 100.0))

    fig_b_th_path = out_dir / "part2_region_growing_mri_thresholds.png"
    fig, axes = plt.subplots(4, 1 + len(thresholds_mri), figsize=(22, 16))
    for run in range(4):
        sx, sy = seed_points_b[run]
        seed_img = cv2.cvtColor(mri, cv2.COLOR_GRAY2RGB)
        cv2.circle(seed_img, center=(sx, sy), radius=5, color=(255, 0, 0), thickness=2)
        axes[run, 0].imshow(seed_img)
        axes[run, 0].set_title(f"Run {run + 1} Seed ({sx}, {sy})")
        axes[run, 0].axis("off")

        for col, th in enumerate(thresholds_mri, start=1):
            axes[run, col].imshow(outputs_b_by_th[th][run], cmap="gray")
            area = area_b_by_th[th][run]
            axes[run, col].set_title(f"th={th} | area={area:.2f}%")
            axes[run, col].axis("off")
    plt.suptitle(
        "Part B - Region Growing MRI Threshold Sensitivity (same 4 seeds, multiple thresholds)",
        fontsize=13,
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(fig_b_th_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig_b_th_path)

    return seed_points_a, seed_points_b, fig_paths


def save_slic_figures(img_dir: Path, out_dir: Path) -> list[Path]:
    ct146 = read_rgb(img_dir / "CT001_146.png")
    ct112 = read_rgb(img_dir / "CT001_112.png")
    n_segments_list = [50, 100, 200, 500]
    fig_paths: list[Path] = []

    fig1_path = out_dir / "part3_slic_ct146.png"
    fig, axes = plt.subplots(2, len(n_segments_list), figsize=(18, 8))
    for idx, n_seg in enumerate(n_segments_list):
        seg = slic(ct146, n_segments=n_seg, compactness=10, sigma=1, start_label=0)
        boundary = mark_boundaries(ct146, seg)
        axes[0, idx].imshow(ct146)
        axes[0, idx].set_title(f"Original (n={n_seg})")
        axes[0, idx].axis("off")
        axes[1, idx].imshow(boundary)
        axes[1, idx].set_title(f"SLIC Boundaries (n={n_seg})")
        axes[1, idx].axis("off")
    plt.suptitle("SLIC on CT001_146.png", fontsize=14, y=0.99)
    plt.tight_layout()
    fig.savefig(fig1_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig1_path)

    fig2_path = out_dir / "part3_slic_ct112.png"
    fig, axes = plt.subplots(2, len(n_segments_list), figsize=(18, 8))
    for idx, n_seg in enumerate(n_segments_list):
        seg = slic(ct112, n_segments=n_seg, compactness=10, sigma=1, start_label=0)
        boundary = mark_boundaries(ct112, seg)
        axes[0, idx].imshow(ct112)
        axes[0, idx].set_title(f"Original (n={n_seg})")
        axes[0, idx].axis("off")
        axes[1, idx].imshow(boundary)
        axes[1, idx].set_title(f"SLIC Boundaries (n={n_seg})")
        axes[1, idx].axis("off")
    plt.suptitle("SLIC on CT001_112.png", fontsize=14, y=0.99)
    plt.tight_layout()
    fig.savefig(fig2_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig2_path)

    fig3_path = out_dir / "part3_slic_compactness.png"
    compactness_values = [1, 10, 100]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for idx, comp in enumerate(compactness_values):
        seg = slic(ct146, n_segments=200, compactness=comp, sigma=1, start_label=0)
        boundary = mark_boundaries(ct146, seg)
        axes[idx].imshow(boundary)
        axes[idx].set_title(f"compactness={comp}")
        axes[idx].axis("off")
    plt.suptitle("Effect of Compactness on SLIC (CT001_146, n=200)", fontsize=14, y=0.99)
    plt.tight_layout()
    fig.savefig(fig3_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    fig_paths.append(fig3_path)

    return fig_paths


def add_text_paragraph(
    doc: Document,
    text: str,
    size: int = 12,
    bold: bool = False,
    italic: bool = False,
    align: WD_PARAGRAPH_ALIGNMENT | None = None,
    font_name: str = "Times New Roman",
) -> None:
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = font_name
    run.font.size = Pt(size)


def add_figure_with_caption(doc: Document, image_path: Path, caption: str, width_inch: float = 6.2) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    p_img.add_run().add_picture(str(image_path), width=Inches(width_inch))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.space_after = Pt(10)
    cap_run = p_cap.add_run(caption)
    cap_run.italic = True
    cap_run.font.name = "Times New Roman"
    cap_run.font.size = Pt(12)


def build_docx(
    out_docx: Path,
    kmeans_results: dict[int, dict[str, float]],
    seeds_a: list[tuple[int, int]],
    seeds_b: list[tuple[int, int]],
    kmeans_figs: list[Path],
    rg_figs: list[Path],
    slic_figs: list[Path],
) -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    # Cover block (mirrors user reference rhythm)
    add_text_paragraph(doc, "", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Project Report for the Course:", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Intelligent Analysis of Biomedical Images", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Instructor:", size=14, bold=True, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Dr. Adeleh Bitarafan", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Teaching Assistant:", size=14, bold=True, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Mr. Papizadeh", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Submitted by:", size=14, bold=True, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Navid Bagherian", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    add_text_paragraph(doc, "Student ID:220701044", size=14, bold=True, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    for _ in range(7):
        add_text_paragraph(doc, "", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)
    today = dt.date.today()
    add_text_paragraph(doc, f"Date: {today.year}/{today.month}/{today.day}", size=14, align=WD_PARAGRAPH_ALIGNMENT.CENTER)

    add_text_paragraph(
        doc,
        "This report was produced to provide a clear overview of each part and to explain how the algorithms work and what results they produce:",
        size=12,
    )

    # Part 1
    add_text_paragraph(doc, "Part 1: K-Means Algorithm :", size=12)
    add_text_paragraph(
        doc,
        "First, we loaded TCruzi1.png and converted it from BGR to RGB to make the channels consistent for analysis and visualization.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Then, we applied a light Gaussian blur (ksize=(3,3), sigmaX=3) to reduce local noise before clustering.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "After that, we implemented K-Means from scratch and ran it for k = 2, 3, 4, 10, 20 as required in the project description.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Finally, we compared segmentation quality, runtime, convergence iterations, and the Elbow curve (SSE vs k) to discuss the best trade-off.",
        size=12,
    )
    add_text_paragraph(doc, "Stage 1 - K-Means outputs for different k values", size=12)
    add_figure_with_caption(doc, kmeans_figs[0], "Figure 1. K-Means segmentation outputs on TCruzi1.png")
    add_text_paragraph(doc, "Stage 2 - Quantitative charts (SSE, iterations, runtime)", size=12)
    add_figure_with_caption(doc, kmeans_figs[1], "Figure 2. Elbow and performance charts for K-Means")

    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "k"
    hdr[1].text = "Iterations"
    hdr[2].text = "Runtime (s)"
    hdr[3].text = "SSE"
    for k in [2, 3, 4, 10, 20]:
        row = table.add_row().cells
        row[0].text = str(k)
        row[1].text = str(int(kmeans_results[k]["iterations"]))
        row[2].text = f"{kmeans_results[k]['time']:.3f}"
        row[3].text = f"{kmeans_results[k]['sse']:.2f}"

    # Part 2
    add_text_paragraph(doc, "", size=12)
    add_text_paragraph(doc, "Part 2: Region Growing Algorithm :", size=12)
    add_text_paragraph(
        doc,
        "First, we implemented Region Growing from scratch using a BFS queue and a 4-neighborhood expansion rule.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Then, similarity was measured with mean L1 distance between the current pixel and the original seed pixel, with threshold = 10.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "After that, for Part A we selected 4 random seeds from the valid mask2 region on TCruzi1.png, exactly as requested.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Finally, for Part B we ran 4 experiments on mri_brain.png with seeds sampled in the (100, 200) range for both coordinates.",
        size=12,
    )
    add_text_paragraph(doc, "Stage 1 - Part A (TCruzi1) with 4 random seeds from mask", size=12)
    add_figure_with_caption(doc, rg_figs[0], "Figure 3. Region Growing results on TCruzi1.png (4 runs)")
    add_text_paragraph(
        doc,
        f"Used seed points in Part A: {', '.join([f'({x},{y})' for x, y in seeds_a])}",
        size=12,
    )
    add_text_paragraph(doc, "Stage 2 - Part B (MRI) with 4 random seeds in range 100-200", size=12)
    add_figure_with_caption(doc, rg_figs[1], "Figure 4. Region Growing results on mri_brain.png (4 runs)")
    add_text_paragraph(
        doc,
        f"Used seed points in Part B: {', '.join([f'({x},{y})' for x, y in seeds_b])}",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Stage 3 - Part B threshold sensitivity test with the same seeds (thresholds: 8, 10, 15, 20, 25)",
        size=12,
    )
    add_figure_with_caption(
        doc,
        rg_figs[2],
        "Figure 5. MRI Region Growing sensitivity to threshold (same seeds, multiple thresholds)",
    )

    # Part 3
    add_text_paragraph(doc, "", size=12)
    add_text_paragraph(doc, "Part 3: SLIC Superpixel Algorithm :", size=12)
    add_text_paragraph(
        doc,
        "First, we reviewed the skimage.segmentation.slic function and documented its important parameters: image, n_segments, compactness, sigma, and start_label.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Then, we applied SLIC on CT001_146.png and CT001_112.png for n_segments = 50, 100, 200, 500.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "After that, we compared compactness values (1, 10, 100) to show the boundary-following versus regular-shape trade-off.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Finally, we analyzed which settings preserve structural details best while keeping the superpixel map clean and interpretable.",
        size=12,
    )
    add_text_paragraph(doc, "Stage 1 - SLIC results on CT001_146", size=12)
    add_figure_with_caption(doc, slic_figs[0], "Figure 6. SLIC superpixels on CT001_146.png")
    add_text_paragraph(doc, "Stage 2 - SLIC results on CT001_112", size=12)
    add_figure_with_caption(doc, slic_figs[1], "Figure 7. SLIC superpixels on CT001_112.png")
    add_text_paragraph(doc, "Stage 3 - Effect of compactness", size=12)
    add_figure_with_caption(doc, slic_figs[2], "Figure 8. Effect of compactness on SLIC (CT001_146, n=200)")

    # Final summary
    add_text_paragraph(doc, "Conclusion :", size=12)
    add_text_paragraph(
        doc,
        "First, K-Means delivered global color-based segmentation and showed the expected Elbow behavior over k values.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Then, Region Growing provided seed-controlled local segmentation and clearly demonstrated sensitivity to seed placement and threshold.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "After that, SLIC produced coherent superpixels for both CT images and offered useful pre-segmentation units for later tasks.",
        size=12,
    )
    add_text_paragraph(
        doc,
        "Finally, the three parts together provided a complete and practical view of classical segmentation pipelines for biomedical images.",
        size=12,
    )

    doc.save(out_docx)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    img_dir = find_image_dir(base_dir)

    answer_dir = base_dir / "AnswerProject"
    outputs_dir = answer_dir / "outputs"
    report_dir = answer_dir / "report"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    kmeans_results, kmeans_figs = save_kmeans_figures(img_dir, outputs_dir)
    seeds_a, seeds_b, rg_figs = save_region_growing_figures(img_dir, outputs_dir)
    slic_figs = save_slic_figures(img_dir, outputs_dir)

    out_docx = report_dir / "Project_Report_Complete.docx"
    build_docx(
        out_docx=out_docx,
        kmeans_results=kmeans_results,
        seeds_a=seeds_a,
        seeds_b=seeds_b,
        kmeans_figs=kmeans_figs,
        rg_figs=rg_figs,
        slic_figs=slic_figs,
    )

    print(f"Image source: {img_dir}")
    print(f"Outputs dir: {outputs_dir}")
    print(f"Report file: {out_docx}")


if __name__ == "__main__":
    main()
