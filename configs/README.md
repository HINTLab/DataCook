# Imaging configurations

Use the two commands in the [root quick start](../README.md#quick-start-one-bloodmnist-run). `--config_path` is the directory that contains the YAML, and `--version` is the filename without `.yaml`. In the dataset flags, use the exact dataset name below; for cooked inputs use its `Poison`-prefixed counterpart (for example, `PoisonBreastMNIST`).

| Configuration directory | Input tensor shape per sample | Default `--version` | Datasets |
| --- | --- | --- | --- |
| [`medmnist/`](medmnist/) | `3 28 28` | `resnet18` | 12 standard 2D datasets |
| [`medmnist3d/`](medmnist3d/) | `1 28 28 28` | `resnet18_3d` | 6 volumetric datasets |
| [`medmnisthighresolution/`](medmnisthighresolution/) | `3 224 224` | `resnet18_high_resolution` | BreastMNIST, PneumoniaMNIST, RetinaMNIST |

- Append the input shape after the train or test count for `--noise_shape` and `--test_noise_shape` in the fingerprint command. High-resolution inputs also require `--high_resolution` in **both** commands.
- For standard 2D, start with batch size 128 and `--epsilon 8 --step_size 1.6`; for 3D, start with batch size 16 and `--epsilon 32 --step_size 6.4`. High-resolution images use `--epsilon 8 --step_size 1.6` and train/eval batch sizes 16/32 for BreastMNIST and RetinaMNIST or 8/16 for PneumoniaMNIST. These budgets assume `--epsilon_scale pixel`. Pass the train and eval batch sizes explicitly to both commands.
- The cooked paths are `<fingerprint_run>/<surrogate_version>/ae` and `<fingerprint_run>/<surrogate_version>/ae_test`. For ChestMNIST and 3D, append `/perturb_data.npz` to each path.

## Switching models

BloodMNIST includes [ResNet-50](medmnist/bloodmnist/resnet50.yaml), [VGG16](medmnist/bloodmnist/vgg16.yaml), and [ConvNeXt-Tiny](medmnist/bloodmnist/convnext_tiny.yaml) presets alongside ResNet-18. For example, keep `--config_path configs/medmnist/bloodmnist` and change `--version resnet18` to `--version resnet50` in both quick-start commands. Use a new run directory and point the second command to `resnet50/ae` and `resnet50/ae_test` inside that directory.

For another 28×28 dataset, copy its YAML to a new filename in the same directory, then change only the `model:` block to start:

| `model.name` | Model-specific YAML keys (in addition to `num_classes`) |
| --- | --- |
| `ResNet18`, `ResNet50` | `n_channel: 3`; optional `pretrained: false` |
| `VGG` | `vgg_name: VGG16`, `n_channel: 3` |
| `convnext_tiny` | `in_chans: 3`; optional `pretrained: false` |

Keep the target dataset's class count and loss. In particular, retain `task_type: multilabel` and `BCEWithLogitsLoss` for ChestMNIST. Use the dedicated `ResNet18_3d` (one input channel) and `ResNet18_224` (three input channels) presets for volumes and high-resolution images, respectively. The standard-resolution VGG preset is not a high-resolution or 3D model.

The surrogate and protected model can use different `--version` values. If you change only the protected model, keep the cooked paths pointed at the **surrogate's** version. For a matched CP/PP comparison, train a clean model with the protected architecture on raw data using `train.py --train --evaluation_role clean`; set all three data arguments to their raw equivalents and export that model's clean predictions. The clean export from the fingerprinting step describes the surrogate, not a different architecture.

### Registering a custom model

Add a module under [`datacook/models/`](../datacook/models/), decorate the model class or factory with `@mlconfig.register`, and import the new module in [`datacook/models/__init__.py`](../datacook/models/__init__.py). Set `model.name` to the registered Python name and pass any constructor arguments as sibling keys. The model must accept the modality's input shape (including the batch dimension) and return raw logits of shape `[batch_size, num_classes]` for the configured loss. Use a new YAML filename and pass its stem as `--version`.

## Dataset split sizes

The three high-resolution presets use the same split counts as their standard-resolution counterparts.

| Dataset | Modality | Train count (`--noise_shape`) | Test count (`--test_noise_shape`) |
| --- | --- | ---: | ---: |
| BloodMNIST | 2D | 11,959 | 3,421 |
| BreastMNIST | 2D | 546 | 156 |
| ChestMNIST | 2D, multilabel | 78,468 | 22,433 |
| DermaMNIST | 2D | 7,007 | 2,005 |
| OCTMNIST | 2D | 97,477 | 1,000 |
| OrganAMNIST | 2D | 34,561 | 17,778 |
| OrganCMNIST | 2D | 12,975 | 8,216 |
| OrganSMNIST | 2D | 13,932 | 8,827 |
| PathMNIST | 2D | 89,996 | 7,180 |
| PneumoniaMNIST | 2D | 4,708 | 624 |
| RetinaMNIST | 2D | 1,080 | 400 |
| TissueMNIST | 2D | 165,466 | 47,280 |
| AdrenalMNIST3D | 3D | 1,188 | 298 |
| FractureMNIST3D | 3D | 1,027 | 240 |
| NoduleMNIST3D | 3D | 1,158 | 310 |
| OrganMNIST3D | 3D | 971 | 610 |
| SynapseMNIST3D | 3D | 1,230 | 352 |
| VesselMNIST3D | 3D | 1,335 | 382 |
