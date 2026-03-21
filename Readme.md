# MOSAIC: Multi-Granularity OOD Detection for IoT Networks via Self-Aligned In-Distribution Consistency

Official code repository for the paper *"MOSAIC: Multi-Granularity OOD Detection for IoT Networks via Self-Aligned In-Distribution Consistency"*.

## Overview

Deploying graph neural networks (GNNs) in real-world IoT environments faces a critical reliability challenge: GNNs tend to make overconfident predictions on inputs that deviate from the training distribution. Existing approaches predominantly follow the **OOD-exposure paradigm**, which relies on auxiliary OOD samples—either collected from external sources or synthesized via generative models—to explicitly regularize the separation between in-distribution (ID) and OOD scores. However, this paradigm is fundamentally constrained by two issues:

1. **Distribution gap**: Real OOD samples are difficult to acquire in advance for evolving IoT ecosystems, while synthetically generated pseudo-OOD samples often fail to approximate true OOD patterns, leading to distributional mismatch.
2. **Hyperparameter sensitivity**: Margin-based OOD regularization terms depend heavily on energy thresholds and weighting coefficients that cannot be properly tuned without OOD labels, making reliable deployment impractical.

**MOSAIC** takes a fundamentally different approach: instead of attempting to model the unknown OOD distribution, it thoroughly characterizes what constitutes in-distribution data from multiple complementary perspectives. Nodes that deviate from these established ID patterns are naturally flagged as OOD, without any assumptions about OOD distributions.

### Multi-Granularity Detection Strategy

MOSAIC examines each node through three complementary granularities:

- **Macro level** — Measures holistic distributional deviation by computing the cosine distance between each node's embedding and a distance-weighted global ID centroid.
- **Meso level** — Captures class-aware boundary deviation through the minimum Euclidean distance to class-specific centroids, identifying nodes that lie outside all known category boundaries.
- **Micro level** — Evaluates representational stability under stochastic feature masking. OOD nodes tend to exhibit greater sensitivity to input perturbations due to the lack of stable support in the learned feature space.

These three scoring perspectives are unified via z-score normalization, enabling robust detection across diverse OOD shift patterns. A **homoscedastic uncertainty framework** is further adopted to automatically balance the associated training objectives through learnable log-variance parameters, eliminating the need for manual hyperparameter tuning.

## Dependencies

- Ubuntu 16.04.6
- CUDA 10.2
- PyTorch 1.9.0
- PyTorch Geometric 2.0.3

Additional package requirements are listed in `requirements.txt`.

## Task Formulation

Given a set of training nodes interconnected as a graph, the goal is to learn a classifier that can (1) reliably distinguish OOD nodes—whose distribution differs from that of the training data—at test time, while (2) maintaining strong classification accuracy on in-distribution test nodes. Unlike OOD detection in the image domain, graph-structured data introduces additional complexity due to inter-node dependencies.

We consider two standard evaluation protocols:

- **Without OOD exposure**: Training uses only ID data (IND-Tr). At test time, the model must discriminate between ID test nodes (IND-Te) and OOD test nodes (OOD-Te).
- **With OOD exposure**: In addition to IND-Tr, auxiliary OOD training data (OOD-Tr) is available during training. Evaluation remains the same: separating IND-Te from OOD-Te.

## Benchmark Construction

We establish comprehensive benchmarks covering both real-world distribution shifts and synthetic perturbations, spanning single-graph and multi-graph settings. Detailed implementation can be found in `MOSAIC/dataset.py`.

**Twitch** (multi-graph): The DE subgraph serves as the ID source, EN is used as OOD training data, and ES/FR/RU constitute the OOD test set. ID data is randomly partitioned into train/validation/test with a 1:1:8 ratio.

**Arxiv** (single-graph, with temporal context): Publication timestamps provide natural domain labels for partitioning nodes into ID, OOD training, and OOD test splits. The ID portion follows the same 1:1:8 random split.

**Cora / Amazon / Coauthor** (single-graph, without context): The original graph data serves as ID, with standard public splits used for train/validation/test. OOD data is constructed through three distinct perturbation strategies:
- *Structure manipulation*: Stochastic block models generate synthetic graph structures.
- *Feature interpolation*: Random interpolation produces artificial node features.
- *Label leave-out*: A subset of classes is held out entirely as OOD.

**Evaluation metrics**: OOD detection quality is assessed using AUROC, AUPR, and FPR95 on the task of separating IND-Te from OOD-Te.

## Getting Started

1. Set up a conda environment and install all dependencies from `requirements.txt`.

2. Create the data directory at `../_data`. All datasets used in this work are publicly available through PyTorch Geometric and the OGB package, and will be downloaded automatically upon running the training scripts.

3. Refer to the guidelines below for running experiments under different configurations.