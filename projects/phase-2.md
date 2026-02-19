# Phase 2 - Full Project Explanation

Phase 2 moves from classical methods to neural networks. The core objective is to evaluate both **MLP** and **CNN** models on `MNIST` with structured experiments and clear comparisons.

## 1) Data Preparation

- Downloaded and verified MNIST files
- Normalized pixel values
- Flattened images for MLP (`28x28 -> 784`)
- Reshaped tensors for CNN (`28x28x1`)

## 2) MLP Section (Part 2.1)

### Experiment path

The following variables were tested step by step:

1. Weight initialization
2. Batch size
3. Hidden layer size using 5-fold cross-validation
4. Learning rate
5. L2 regularization
6. Early stopping

### Key outcomes

- Best hidden units: **1000**
- Best L2 value: **0**
- Test accuracy (best hidden model): **90.45%**
- Test accuracy (best L2 model): **90.45%**
- Test accuracy (early stopping model): **92.50%**

Main observation: MLP performance is sensitive to initialization and tuning, and validation curves become more stable after better hyperparameter control.

## 3) CNN Section (Part 2.2)

### Experiment path

1. Baseline model (Table-1 style) with `5x5` kernels, ReLU, and Adam
2. Activation comparison: `ReLU`, `Tanh`, `Sigmoid`
3. Architecture comparison: Table-1 vs Table-2 style
4. Complexity and accuracy trade-off analysis

### Key outcomes

- Baseline test accuracy: **97.73%**
- Alternative architecture test accuracy: **98.12%**
- Baseline parameters: **1,663,370**
- Alternative architecture parameters: **1,676,266**

Main observation: the alternative architecture slightly increases complexity but improves final accuracy.

## 4) Colab Execution Documentation (Part 2.3)

- The execution process is documented step by step
- `52` chronological screenshots are included in `phase-2/colab-screenshots`
- Each stage explains:
  - what is happening
  - why it matters
  - how to read the output
  - how it links to the next step

## Important Phase 2 Files

- Main notebook: `phase-2/notebooks/Project_Phase2_JN.ipynb`
- Output charts and figures: `phase-2/outputs`
- Final Word report: `phase-2/report/Project_Phase2_Report.docx`
- Colab screenshot log: `phase-2/colab-screenshots`

## Phase 2 Takeaway

Phase 2 confirms that tuned MLP models can perform well, but CNNs remain stronger and more stable for image classification, especially when spatial patterns matter.
