# IABI Vision Atlas

این ریپو نسخه تمیز و یکپارچه پروژه درس **Intelligent Analysis of Biomedical Images** هست که هر دو فاز را کنار هم نگه می‌دارد:

- `Phase 1`: Classical Image Segmentation (K-Means, Region Growing, SLIC)
- `Phase 2`: Deep Learning on MNIST (MLP, CNN + تحلیل هایپرپارامتر)

## ساختار پروژه

```text
iabi-vision-atlas/
├── phase-1/
│   ├── code/
│   ├── notebooks/
│   ├── outputs/
│   └── report/
├── phase-2/
│   ├── notebooks/
│   ├── outputs/
│   ├── report/
│   └── colab-screenshots/
└── projects/
    ├── phase-1.md
    └── phase-2.md
```

## خلاصه سریع فازها

### فاز ۱ (Segmentation)

- پیاده‌سازی و تحلیل **K-Means** برای `k` های مختلف
- پیاده‌سازی **Region Growing** با seed و threshold
- اجرای **SLIC Superpixels** و بررسی اثر `n_segments` و `compactness`
- گزارش کامل: `phase-1/report/PHASE1_Project_Report.md`

### فاز ۲ (MLP + CNN)

- آموزش MLP با تحلیل:
  - وزن اولیه
  - batch size
  - تعداد نورون hidden
  - learning rate
  - regularization (L2) + early stopping
- آموزش CNN baseline و مقایسه:
  - activation function
  - معماری Table-1 vs Table-2
- خروجی‌ها و نمودارها: `phase-2/outputs`
- گزارش نهایی: `phase-2/report/Project_Phase2_Report.docx`
- مستند اجرای Colab: `phase-2/colab-screenshots` (52 تصویر)

## مسیر مطالعه پیشنهادی

1. اول `projects/phase-1.md` را بخوان.
2. بعد `projects/phase-2.md` را بخوان.
3. برای جزئیات کامل، وارد notebook ها و report های هر فاز شو.

## نتایج کلیدی

- بهترین دقت تست MLP با early stopping: **92.50%**
- دقت تست CNN baseline: **97.73%**
- دقت تست CNN معماری جایگزین: **98.12%**

## نویسنده

- Navid Bagherian
- Student ID: 220701044
