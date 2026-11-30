# DataCook

[![arXiv](https://img.shields.io/badge/arXiv-2403.17755-b31b1b.svg)](https://arxiv.org/abs/2403.17755)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-yellow.svg)](LICENSE)

Official implementation of **DataCook: Exploring Anti-Adversarial Fingerprints for Healthcare Data Usage Control**, accepted by *Meta-Radiology* (2026).

Sihan Shang, Jun Yan, Danli Shi, Haizhong Zheng, Shuangjia Zheng, Wei Zhao, and Jiancheng Yang.

> The journal DOI has not yet been assigned. The accepted paper and current metadata are available from [arXiv:2403.17755](https://arxiv.org/abs/2403.17755).

## Overview

DataCook explores deployment-stage healthcare data usage control using anti-adversarial fingerprints. A private cooking procedure is applied before data distribution. Models trained on cooked data may preserve predictive utility on similarly cooked inputs while performing less effectively on raw inputs.

The method is a **task-dependent proof of concept**, not a universal mechanism for preventing unauthorized data use. Its behavior depends on the dataset, modality, task, metric, model, and perturbation budget.

![DataCook overview](images/Overview.png)

## Quick start: one BloodMNIST run

From the repository root, set up Python 3.8 and the tested PyTorch 2.0 dependencies:

```bash
conda create -n datacook python=3.8 -y
conda activate datacook
pip install -r requirements.txt
mkdir -p ../datasets
```

The commands below run with seed 0 on the first GPU. The first run downloads missing [MedMNIST](https://medmnist.com/) data into `../datasets` and fetches the default pretrained ResNet weights. Only a few representative model configs are included.

```bash
export CUDA_VISIBLE_DEVICES=0
data_root=../datasets
run_dir=../datacook-runs/bloodmnist-seed0
config_dir=configs/MedMNIST/BloodMNIST
```

1. Train the surrogate on raw inputs and generate the cooked train/test splits:

```bash
python perturbation.py --config_path "$config_dir" --version resnet18 \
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
python main.py --train --config_path "$config_dir" --version resnet18 \
  --exp_name "$run_dir/protected" --seed 0 --deterministic \
  --train_data_type PoisonBloodMNIST --train_data_path "$run_dir/resnet18/ae" \
  --test_data_type BloodMNIST --test_data_path "$data_root" \
  --recover_test_data_type PoisonBloodMNIST \
  --recover_test_data_path "$run_dir/resnet18/ae_test" \
  --train_batch_size 128 --eval_batch_size 128 \
  --export_predictions_dir "$run_dir/predictions"
```

The three files in `$run_dir/predictions/` are `clean.npz` (raw-trained surrogate on raw), `unauthorized_raw.npz` (protected model on raw), and `authorized_cooked.npz` (protected model on cooked). Each contains its own labels and probabilities. Compute CP as unauthorized minus clean, and PP as authorized minus clean, using the same metric. For DataCook (Adv), use `--attack_type datacook_adv` in step 1 and choose a separate run directory.

## Other examples

Use the same two commands with a separate run directory and the settings below. Set `--config_path` to the YAML's parent directory and use the given model name in both commands and the cooked paths. Replace `BloodMNIST` and `PoisonBloodMNIST` with the chosen dataset name and its `Poison`-prefixed form. Pass the indicated batch size to both commands.

| Dataset | Model config | Train / test noise shape | Batch | `epsilon` / `step_size` |
| --- | --- | --- | ---: | --- |
| ChestMNIST | [resnet18](configs/MedMNIST/ChestMNIST/resnet18.yaml) | `78468 3 28 28` / `22433 3 28 28` | 128 | `8` / `1.6` |
| OrganMNIST3D | [resnet18_3d](configs/MedMNIST/OrganMNIST3D/resnet18_3d.yaml) | `971 1 28 28 28` / `610 1 28 28 28` | 16 | `32` / `6.4` |

For ChestMNIST and OrganMNIST3D, append `/perturb_data.npz` to both cooked paths in step 2.

The original structured-data example is [Pima Diabetes](TableData/). Supply `TableData/dataset/diabetes.csv` yourself, then run `python MLP_diabete.py` followed by `python PrivacyAttacker_diabetes.py --attack_type datacook` from inside `TableData/` on a CUDA machine.

This repository contains representative examples, not the full set of paper experiments or analysis scripts.

## Models and external resources

The included backbones are [2D ResNet-18](models/ResNet.py) and [3D ResNet-18](models/ResNet3d.py). For other architectures, see the upstream [VGG](https://docs.pytorch.org/vision/stable/models/vgg.html) and [ConvNeXt](https://docs.pytorch.org/vision/stable/models/convnext.html) implementations and weights. They are not drop-in configurations for this release. To run Unlearnable Clusters, use the [original authors' implementation](https://github.com/jiamingzhang94/Unlearnable-Clusters).

Keep datasets, weights, predictions, and run outputs out of version control. The imaging example writes to a sibling directory.

## Citation

```bibtex
@misc{shang2026datacook,
  title         = {DataCook: Exploring Anti-Adversarial Fingerprints for Healthcare Data Usage Control},
  author        = {Shang, Sihan and Yan, Jun and Shi, Danli and Zheng, Haizhong and Zheng, Shuangjia and Zhao, Wei and Yang, Jiancheng},
  year          = {2026},
  eprint        = {2403.17755},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2403.17755},
  note          = {Accepted for publication in Meta-Radiology}
}
```

The citation will be updated when the journal DOI and final bibliographic record become available.

## Acknowledgements

Parts of the implementation were adapted from:

- [Unlearnable Examples](https://github.com/HanxunH/Unlearnable-Examples)
- [Unlearnable Clusters](https://github.com/jiamingzhang94/Unlearnable-Clusters)

Please also cite the original MedMNIST datasets and the baseline methods used in an experiment.

## License

This repository is released under the [Apache License 2.0](LICENSE). Dataset access and redistribution remain subject to the licenses and terms of the original data providers.

## Contact

For questions about the code, contact Sihan Shang at [loveligo97@gmail.com](mailto:loveligo97@gmail.com).
