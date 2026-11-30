# DataCook

[![arXiv](https://img.shields.io/badge/arXiv-2403.17755-b31b1b.svg)](https://arxiv.org/abs/2403.17755)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-yellow.svg)](LICENSE)

Official implementation of **DataCook: Exploring anti-adversarial fingerprints for healthcare data usage control**, published in [*Meta-Radiology*](https://doi.org/10.1016/j.metrad.2026.100251) (2026).

Sihan Shang, Jun Yan, Danli Shi, Haizhong Zheng, Shuangjia Zheng, Wei Zhao, and Jiancheng Yang.

## Overview

DataCook explores deployment-stage healthcare data usage control using anti-adversarial fingerprints. A private cooking procedure is applied before data distribution. Models trained on cooked data may preserve predictive utility on similarly cooked inputs while performing less effectively on raw inputs.

The method is a **task-dependent proof of concept**, not a universal mechanism for preventing unauthorized data use. Its behavior depends on the dataset, modality, task, metric, model, and perturbation budget.

![DataCook overview](assets/overview.png)

## Quick start: one BloodMNIST run

From the repository root, set up Python 3.8 and the tested PyTorch 2.0 dependencies:

```bash
conda create -n datacook python=3.8 -y
conda activate datacook
pip install -r requirements.txt
mkdir -p ../datasets
```

The commands below run with seed 0 on the first GPU. The first run downloads missing [MedMNIST](https://medmnist.com/) data into `../datasets` and fetches the default pretrained ResNet weights.

```bash
export CUDA_VISIBLE_DEVICES=0
data_root=../datasets
run_dir=../datacook-runs/bloodmnist-seed0
config_dir=configs/medmnist/bloodmnist
```

1. Train the surrogate on raw inputs and generate the cooked train/test splits:

```bash
python generate_fingerprints.py --config_path "$config_dir" --version resnet18 \
  --exp_name "$run_dir" --seed 0 --deterministic \
  --train_data_type BloodMNIST --train_data_path "$data_root" \
  --test_data_type BloodMNIST --test_data_path "$data_root" \
  --recover_test_data_type BloodMNIST --recover_test_data_path "$data_root" \
  --noise_shape 11959 3 28 28 --test_noise_shape 3421 3 28 28 \
  --attack_type datacook --epsilon 8 --epsilon_scale pixel \
  --step_size 1.6 --num_steps 20 --universal_stop_error 0.01 \
  --export_predictions_dir "$run_dir/predictions"
```

2. Train on the cooked split, then evaluate the same model on raw and cooked test inputs:

```bash
python train.py --train --config_path "$config_dir" --version resnet18 \
  --exp_name "$run_dir/protected" --seed 0 --deterministic \
  --train_data_type PoisonBloodMNIST --train_data_path "$run_dir/resnet18/ae" \
  --test_data_type BloodMNIST --test_data_path "$data_root" \
  --recover_test_data_type PoisonBloodMNIST \
  --recover_test_data_path "$run_dir/resnet18/ae_test" \
  --train_batch_size 128 --eval_batch_size 128 \
  --export_predictions_dir "$run_dir/predictions"
```

The three files in `$run_dir/predictions/` are `clean.npz` (raw-trained surrogate on raw), `unauthorized_raw.npz` (protected model on raw), and `authorized_cooked.npz` (protected model on cooked). Each contains its own labels and probabilities. Compute CP as unauthorized minus clean, and PP as authorized minus clean, using the same metric. For DataCook (Adv), use `--attack_type datacook_adv` in step 1 and choose a separate run directory.

## MedMNIST configurations

`configs/` is split into [MedMNIST 2D](configs/medmnist/), [MedMNIST 3D](configs/medmnist3d/), and [MedMNIST high-resolution (224×224)](configs/medmnisthighresolution/). See the [configuration guide](configs/README.md) for dataset split sizes, flags, and how to swap models. The included configurations are runnable examples, not a claim that every preset appears in the paper.

## Tabular datasets

- **Pima Indians Diabetes:** [Download `diabetes.csv` (Plotly mirror)](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv).
- **Hepatitis C Prediction:** [Download `hcvdat0.csv` from the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/571/hcv%2Bdata).
- **Systemic Diseases:** [UK Biobank data-access information](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/). This study cohort is not available as a public CSV; access is restricted.

See the [tabular examples](examples/tabular/README.md) for CSV headers, filenames, and training and protection commands.

## Models and external resources

The fingerprint algorithms live in [`datacook/fingerprints.py`](datacook/fingerprints.py), and the steps for surrogate training, search, and export are in [`datacook/cooking/`](datacook/cooking/). The [model implementations](datacook/models/) include standard and high-resolution ResNets, VGG and ConvNeXt-Tiny. To run Unlearnable Clusters, use the [original authors' implementation](https://github.com/jiamingzhang94/Unlearnable-Clusters).

## Citation

```bibtex
@article{shang2026datacook,
  title   = {{DataCook}: Exploring anti-adversarial fingerprints for healthcare data usage control},
  author  = {Shang, Sihan and Yan, Jun and Shi, Danli and Zheng, Haizhong and Zheng, Shuangjia and Zhao, Wei and Yang, Jiancheng},
  journal = {Meta-Radiology},
  year    = {2026},
  volume  = {4},
  number  = {4},
  pages   = {100251},
  doi     = {10.1016/j.metrad.2026.100251},
  url     = {https://doi.org/10.1016/j.metrad.2026.100251}
}
```

## Acknowledgements

Parts of the implementation were adapted from:

- [Unlearnable Examples](https://github.com/HanxunH/Unlearnable-Examples)
- [Unlearnable Clusters](https://github.com/jiamingzhang94/Unlearnable-Clusters)

Please also cite the original MedMNIST datasets and the baseline methods used in an experiment.

## License

This repository is released under the [Apache License 2.0](LICENSE). See the [third-party notices](datacook/models/third_party_licenses.txt) for the bundled VGG and ConvNeXt code. Dataset access and redistribution remain subject to the licenses and terms of the original data providers.

## Contact

For questions about the code, contact Sihan Shang at [loveligo97@gmail.com](mailto:loveligo97@gmail.com).
