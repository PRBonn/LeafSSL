<p align="center">
  <h1 align="center">Self-Supervised Representation Learning
for Few-Shot Plant Variety Classification</h1>

<p align="center">
<img src="https://img.shields.io/badge/python-3670A0?style=flat-square&logo=python&logoColor=ffdd54" /></a>
<a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
</a>

<a href="https://lightning.ai/">
    <img src="https://img.shields.io/badge/Lightning-792EE5?logo=lightning&logoColor=white" />
</a>
<img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" /></a>
</p>
  
  <p align="center">
    <a href="https://www.ipb.uni-bonn.de/people/paul-becker/"><strong>Paul Nelson Becker</strong></a>
    &middot;
    <a href="https://www.ipb.uni-bonn.de/people/elias-marks/"><strong>Elias Marks</strong></a>
    &middot;
    <a href="https://www.ipb.uni-bonn.de/people/linn/"><strong>Yue Linn Chong</strong></a>
    &middot;
    <a href="https://www.ipb.uni-bonn.de/people/theodor-kapler/"><strong>Theodor Kapler</strong></a>
    &middot;
    <a href="https://www.ipb.uni-bonn.de/people/jens-behley/"><strong>Jens Behley</strong></a>
    &middot;
    <a href="https://www.ipb.uni-bonn.de/people/louis-wiesmann/"><strong>Louis Bonerath</strong></a>
    &middot;
    <a href="https://www.ipb.uni-bonn.de/people/cyrill-stachniss/"><strong>Cyrill Stachniss</strong></a>
  </p>

  <h3 align="center">
    <a href="https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/becker2027wacv.pdf">Paper</a> |
    <a href="#">Dataset</a>
  </h3>
</p>

<p align="center">
  <img src="media/overview.jpg" alt="Overview" />
</p>




## Abstract
<details>
<summary><strong>[Click to expand]</strong></summary>
Robots that can monitor and manage fields have the potential to change agriculture. By allowing individual plant treatment, they can enable growing mixed varieties on agricultural fields, increasing resilience, biodiversity, and soil quality. We study few-shot plant variety classification using self-supervised representations to reduce the need for labeled data. Using zero-shot segmentation, we adapt multi-view self-supervised learning by positioning image crops on leaves, based on the observation that discriminative features between plant varieties are often concentrated on their leaves. We introduce a new image dataset containing 98 sugar beet varieties enabling the study of variety classification. On unseen varieties, our method achieves high accuracies, outperforming existing self-supervised and foundation-model representations and substantially narrowing the gap to supervised representations. Our results also suggest that for self-supervised representations for few-shot fine-grained recognition, where views are placed can be more important than how views are augmented.
</details>


## Installation

### 1. Clone the repository

```bash
git clone git@github.com:PRBonn/LeafSSL.git
cd LeafSSL
git init submodule
```

### 2. Create conda environment

```bash

```

### 3. Download Sugarbeet Variety Images

```bash
bash ./scripts/get_data.sh
```

### 4. Download our checkpoints [Optional]

```bash
bash ./scripts/get_weights.sh
```

### 5. Request DinoV3 checkpoint [Optional]

## Train

### ViT-S from scratch

```bash
python -m LeafSSL.train -c LeafSSL/config/sigreg_from_scratch.yaml
```

### ViT-L pretrained
Edit the config file to point towards your local DinoV3 ViT-L checkpoint.
```bash
python -m LeafSSL.train -c LeafSSL/config/sigreg_dinov3_lora.yaml 
```

## Test

### Run Ablation on Val Set

```bash
python -m LeafSSL.test -c LeafSSL/config/test/plant_evaluation_full_val.yaml
```

### Evaluate on Test Set

```bash
python -m LeafSSL.test -c LeafSSL/config/test/plant_evaluation_full_test.yaml
```

## Citation
If this project is useful to your academic work, please cite:
```
@inproceedings{becker2027wacv,
title = {{Self-Supervised Representation Learning for Few-shot Plant Variety Classification}},
author = {P.N. Becker and E.A. Marks and Y.-L. Chong and T. Kapler and J. Behley and L. Wiesmann and C. Stachniss},
year = 2027,
booktitle = wacv
}
```

## Contact
If you have any questions, feel free to contact:
- Paul Nelson Becker {[paul.becker@uni-bonn.de]()}