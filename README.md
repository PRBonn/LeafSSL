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
    <a href="https://phenoroam.phenorob.de/geonetwork/srv/eng/catalog.search#/metadata/23a2c9dc-0ec4-4d77-a42e-bb121ac2758b">Dataset</a>
  </h3>
</p>

<p align="center">
  <img src="cover.png" alt="Overview" />
</p>




## Abstract
<details>
<summary><strong>[Click to expand]</strong></summary>
Robots that can monitor and manage fields have the potential to change agriculture. By allowing individual plant treatment, they can enable growing mixed varieties on agricultural fields, increasing resilience, biodiversity, and soil quality. We study few-shot plant variety classification using self-supervised representations to reduce the need for labeled data. Using zero-shot segmentation, we adapt multi-view self-supervised learning by positioning image crops on leaves, based on the observation that discriminative features between plant varieties are often concentrated on their leaves. We introduce a new image dataset containing 98 sugar beet varieties enabling the study of variety classification. On unseen varieties, our method achieves high accuracies, outperforming existing self-supervised and foundation-model representations and substantially narrowing the gap to supervised representations. Our results also suggest that for self-supervised representations for few-shot fine-grained recognition, where views are placed can be more important than how views are augmented.
</details>


## Installation

The project is developed and tested on Ubuntu 24.04 with PyTorch 2.11.0 and CUDA 13.0.

### 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/PRBonn/LeafSSL.git
cd LeafSSL
```

### 2. Create the conda environment

From the repository root, create the environment declared in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate leafssl
```

This installs the core training stack (Python, PyTorch, Lightning, TorchVision, and the project-specific dependencies) and also installs the bundled `dinov3` package from the repository subdirectory.

### 3. Download Sugarbeet Variety Images

The dataset is publicly available [here](https://phenoroam.phenorob.de/geonetwork/srv/eng/catalog.search#/metadata/23a2c9dc-0ec4-4d77-a42e-bb121ac2758b).
To download it you can use our script. Make sure you have enough local storage, the dataset contains about 180gb of images and you will need close to 360gb of free space to unzip it.
```bash
bash ./scripts/get_data.sh
```
<details>
<summary><strong>Folder Structure</strong></summary>
The data is organized into directories according to the corresponding experimental plot and training split. Each directory contains two subdirectories: "imgs", which contains images of individual sugar beet plants, and "masks", which contains the corresponding leaf segmentation masks.

For example, a file path might look like this: C0_P1_S0_L28/imgs/P0098369_11109.png, with its corresponding leaf segmentation mask located at C0_P1_S0_L28/masks/P0098369_11109.png.

The directory name encodes the plots's position within the experimental field. Specifically, "C0" indicates column 0 and "P1" indicates row 1. Further "S0" indicates that the directory is part of the training split and "L28" indicates the label assigned to the variety planted in the given plot.

The image filenames consist of two identifiers separated by an underscore. "P0098369" refers to the ID of the original, uncropped UAV image from which the individual plant image was extracted, while "11109" is the unique ID assigned to the individual plant. The combination of these two identifiers is unique for each image.
</details>

### 4. Download our checkpoints

```bash
bash ./scripts/get_weights.sh
```

### 5. Request DINOv3 checkpoint

Follow the instructions in the `dinov3` subfolder to obtain the pretrained DINOv3 checkpoint if you want to run the ViT-L pretrained experiments.

## Train

### ViT-S from scratch
Before starting the training, update the following parameters in `LeafSSL/config/test/sigreg_from_scratch.yaml` to point to the correct local paths:
- `db_path`: Path to the local dataset.

```bash
python -m LeafSSL.train -c LeafSSL/config/sigreg_from_scratch.yaml
```

### ViT-L pretrained
Before starting the training, update the following parameters in `LeafSSL/config/test/sigreg_dinov3_lora.yaml` to point to the correct local paths:
- `db_path`: Path to the local dataset.
- `checkpoint_path`: Path to the pretrained DINOv3 checkpoint.

```bash
python -m LeafSSL.train -c LeafSSL/config/sigreg_dinov3_lora.yaml 
```

All our results were obtained using a batch size: 96, to reproduce our results, update the batch size in the respective training config files accordingly.
`LeafSSL/config/test/sigreg_from_scratch.yaml`
`LeafSSL/config/test/sigreg_dinov3_lora.yaml`

## Test

### Evaluate on Test Set
Before running the evaluation, update the following parameters in `LeafSSL/config/test/plant_evaluation_full_test.yaml` to point to the correct local paths:

- `db_path`: Path to the local dataset.
- `checkpoint_path`: Path to the pretrained DINOv3 checkpoint.
- `lora_checkpoint_path`: Path to our provided LoRA checkpoint.

Once these paths have been configured, run the evaluation using:
```bash
python -m LeafSSL.test -c LeafSSL/config/test/plant_evaluation_full_test.yaml
```

## Tensorboard

Both training and testing scrips log their results using tensorboard. To see the logs you can use the following commands in a new terminal:

```bash
conda activate leafssl
tensorboard --logdir LeafSSL/outputs/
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