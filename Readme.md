# MOSAIC: Multi-Granularity OOD Detection for IoT Networks via Self-Aligned In-Distribution Consistency

The official implementation for paper "MOSAIC: Multi-Granularity OOD Detection for IoT Networks via Self-Aligned In-Distribution Consistency"



## Dependence

- Ubuntu 16.04.6
- Cuda 10.2
- Pytorch 1.9.0
- Pytorch Geometric 2.0.3

More information about required packages is listed in `requirements.txt`.

## Problem Settings

Out-of-distribution (OOD) detection on graph-structured data: Given a set of training nodes (inter-connected as a graph), 
One needs to train a robust classifier that can effectively identify OOD nodes (that have disparate distributions than training nodes) in the test set.
In the meanwhile, the classifier should maintain decent classification performance on in-distribution testing nodes. Different from image data, OOD detection on graph data needs to handle data inter-dependence as compared below.

OOD detection often has two specific problem settings, which we introduce in the following figures in comparison with standard supervised learning.



- ***Supervised learning:*** the training and testing are based on data from the same distribution, i.e., in-distribution (IND) data. We use IND-Tr/IND-Val/IND-Te to denote the train/valid/test sets of in-distribution data.

- ***OOD detection w/o exposure***: the training is based on pure IND-Tr, and the model is evaluated by the performance of discriminating IND-Te and out-of-distribution (OOD) data in test set (short as OOD-Te).

- ***OOD detection w/ OOD exposure***: besides IND-Tr, the training stage is exposed to extra OOD data (short as OOD-Tr),
and the model is evaluated on OOD-Te and IND-Te.


## Data Splits and Protocols

For comprehensive evaluation, we introduce new benchmarks for OOD detection on graphs, with regard to distribution shifts of real-world and synthetic settings. Generally, graph datasets can be divided into single-graph and multi-graph datasets, and we follow the principles in [1] for data splits as shown below.

<img width="700" alt="image" src="https://user-images.githubusercontent.com/22075007/219937890-d0739791-8e5b-4dda-b4ea-8f5653728b10.png">

For five datasets in our experiments, due to different properties, the specific data splitting ways are described below. One could refer to `GNNSafe/dataset.py` for detailed implementation of the above data splits.

- **Twitch** (multi-graph dataset): This dataset contains multiple sub-graphs. We use subgraph DE as IND, subgraph EN as OODTr and subgraphs ES, FR, RU as OODTe. The IND is randomly split into IND-Tr/IND-Val/IND-Te with 1:1:8 ratio.

- **Arxiv** (single-graph dataset with context info): This dataset is a single graph where each node has a time label, i.e., when the paper is published.
 We use the time as domain information for splitting nodes into IND, OODTr and OODTe. The IND nodes are randomly split into IND-Tr/IND-Val/IND-Te with 1:1:8 ratio.

- **Cora/Amazon/Coauthor** (single-graph dataset w/o context info): Each of these datasets contain one single graph and no explicit domain label is given. We use the original data as IND, and follow the public splits for train/valid/test partition.
  As for OOD data, we modified the original dataset to obtain OODTr and OODTe, with three different ways:

    - Structure manipulation: adopt stochastic block model to randomly generate a graph for OOD data.
    - Feature interpolation: use random interpolation to create node features for OOD data. 
    - Label leave-out: use nodes with partial classes as IND and leave out others for OODTr and OODTe.

***Evalution Metrics***: the OOD detection performance is measured by AUROC, AUPR, FPR95 for discriminating IND-Te and OOD-Te.



## How to run the code

1. Create a conda environment and install the required packages according to `requirements.txt`.

2. Create a folder `../_data` as data directory. The datasets we used are publicly available from Pytorch Geometric and OGB Package, and will be automatically downloaded when running our training scripts.

3. Follow the guidelines below for running the codes for different purposes.

