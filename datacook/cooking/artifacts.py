"""Write pseudo-label predictions and cooked datasets to disk."""

import os
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from torchvision.utils import save_image

from ..utils import is_multilabel_task
from ..volume_io import save_cooked_array_npz, save_cooked_volume_npz


def save_pseudo_label_artifacts(model, data_loader, output_dir, device, logger):
    """Persist the surrogate predictions actually available during cooking.

    NPZ preserves the shape of multilabel targets and logits.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    for split in ('train_dataset', 'test_dataset'):
        labels_all, logits_all = [], []
        with torch.no_grad():
            for batch in data_loader[split]:
                images, labels = batch[0].to(device), batch[1]
                logits_all.append(model(images).detach().cpu())
                labels_all.append(labels.detach().cpu())
        labels = torch.cat(labels_all).numpy()
        logits = torch.cat(logits_all).numpy()
        path = os.path.join(output_dir, f'pseudo_labels_{split}.npz')
        np.savez_compressed(path, sample_id=np.arange(len(labels)), y_true=labels, logits=logits)
        logger.info('Pseudo-label artifact saved at %s', path)


def check_ssim(lsp_noise, lsp_test_noise, data_loader, num_classes, perturbation_path, device, logger):
    """
    Compute SSIM for LSP-generated perturbations on train and test sets,
    save perturbed images & noise maps, and log average SSIM.
    """
    def _process_dataset(dataset, noise, prefix):
        idx = 0
        count = [0 for _ in range(num_classes)]

        # Create output dirs
        for i in range(num_classes):
            Path(os.path.join(perturbation_path, '..', f'{prefix}', str(i))).mkdir(parents=True, exist_ok=True)
            Path(os.path.join(perturbation_path, '..', f'{prefix}_noisy', str(i))).mkdir(parents=True, exist_ok=True)

        ssim_total = 0
        num_images = 0

        for images, labels in dataset:
            images, labels = images.to(device), labels.to(device)
            for image, label in zip(images, labels):
                sample_noise = torch.tensor(noise[idx]).to(device) if not torch.is_tensor(noise) else noise[idx].to(device)
                perturb_img = torch.clamp(image + sample_noise, 0, 1)
                gt = label.item()

                save_image(perturb_img, os.path.join(perturbation_path, '..', f'{prefix}', str(gt), f'{count[gt]}.png'))
                save_image(sample_noise, os.path.join(perturbation_path, '..', f'{prefix}_noisy', str(gt), f'{count[gt]}.png'))
                count[gt] += 1
                idx += 1

                # Compute SSIM
                img_np = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
                perturb_img_np = perturb_img.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
                current_ssim = ssim(img_np, perturb_img_np, channel_axis=2, data_range=1)
                ssim_total += current_ssim
                num_images += 1

        avg_ssim = ssim_total / num_images
        logger.info(f'Average {prefix} SSIM: {avg_ssim:.4f}')
        return noise
    # Process train and test datasets
    random_noise = _process_dataset(data_loader['train_dataset'], lsp_noise, 'ae')
    random_test_noise = _process_dataset(data_loader['test_dataset'], lsp_test_noise, 'ae_test')

    return random_noise, random_test_noise


def add_samplewise_perturbation(args, logger, num_classes, perturbation_path, random_noise, random_test_noise, data_loader, device, mask_cord_list=[], test_mask_cord_list=[]):
    """
    Apply finalized sample-wise perturbations to datasets (train/test),
    save perturbed images & noise maps, and compute average SSIM.

    """

    # Datasets that need label squeeze from (B,1) -> (B,)
    MED2D = {
        'PathMNIST','DermaMNIST','OCTMNIST','PneumoniaMNIST','RetinaMNIST',
        'BreastMNIST','BloodMNIST','TissueMNIST','OrganAMNIST','OrganCMNIST','OrganSMNIST'
    }

    def _ensure_labels_shape(name, labels):
        if args.train_data_type in MED2D and labels.ndim > 1 and labels.shape[1] == 1:
            return torch.squeeze(labels, 1).long()
        return labels

    def _mkdir_split(prefix):
        for cls in range(num_classes):
            Path(os.path.join(perturbation_path, '..', f'{prefix}', str(cls))).mkdir(parents=True, exist_ok=True)
            Path(os.path.join(perturbation_path, '..', f'{prefix}_noisy', str(cls))).mkdir(parents=True, exist_ok=True)

    def _process_split(loader_key, noise_bank, coords, prefix):
        """Apply noise patches for a given split, save outputs, return avg SSIM."""
        if noise_bank is None:
            logger.info(f"Skip {prefix}: noise_bank is None")
            return 0.0

        is_3d = len(noise_bank.shape) == 5
        is_multilabel = is_multilabel_task(getattr(args, 'task_type', None))
        save_as_npz = is_3d or is_multilabel
        if not save_as_npz:
            _mkdir_split(prefix)
        idx = 0
        ssim_total, num_images = 0.0, 0
        volume_images, volume_labels = [], []

        for images, labels in data_loader[loader_key]:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            labels = _ensure_labels_shape(loader_key, labels).to(device)

            for j, (image, label) in enumerate(zip(images, labels)):
                # prepare patch-only noise mask
                sample_noise = torch.tensor(noise_bank[idx]).to(device) if not torch.is_tensor(noise_bank) else noise_bank[idx].to(device)
                mask = torch.zeros_like(image)
                if image.ndim == 4:
                    x1, x2, y1, y2, z1, z2 = coords[idx]
                    mask[:, x1:x2, y1:y2, z1:z2] = sample_noise
                else:
                    x1, x2, y1, y2 = coords[idx]
                    mask[:, x1:x2, y1:y2] = sample_noise
                sample_noise = mask

                # apply noise
                original = images[j].clone()
                images[j] = torch.clamp(images[j] + sample_noise, 0, 1)

                # save
                if save_as_npz:
                    volume_images.append(images[j].detach().cpu().numpy().astype(np.float32))
                    if is_multilabel:
                        volume_labels.append(label.detach().cpu().numpy().astype(np.int64))
                    else:
                        volume_labels.append(label.item())
                else:
                    gt = label.item()
                    save_image(images[j], os.path.join(perturbation_path, '..', f'{prefix}', str(gt), f'{j}_{idx}.png'))
                    save_image(sample_noise, os.path.join(perturbation_path, '..', f'{prefix}_noisy', str(gt), f'{j}_{idx}.png'))

                # Compute SSIM on the full volume for 3D and channel-last images for 2D.
                if is_3d:
                    img_np = original.squeeze(0).detach().cpu().numpy()
                    pert_np = images[j].squeeze(0).detach().cpu().numpy()
                    ssim_total += ssim(img_np, pert_np, data_range=1)
                else:
                    img_np = original.permute(1, 2, 0).detach().cpu().numpy()
                    pert_np = images[j].permute(1, 2, 0).detach().cpu().numpy()
                    ssim_total += ssim(img_np, pert_np, channel_axis=2, data_range=1)
                num_images += 1
                idx += 1

        if save_as_npz:
            output_dir = Path(perturbation_path).parent / prefix
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / 'perturb_data.npz'
            if is_3d:
                save_cooked_volume_npz(output_path, volume_images, volume_labels)
            else:
                save_cooked_array_npz(output_path, volume_images, volume_labels)
            logger.info('Cooked NPZ split saved at %s', output_path)

        avg = ssim_total / max(1, num_images)
        logger.info(f'Average {prefix} SSIM: {avg:.4f}')
        return avg

    # Train split
    train_ssim = _process_split('train_dataset', random_noise, mask_cord_list, 'ae')

    # Test split
    test_ssim  = _process_split('test_dataset', random_test_noise, test_mask_cord_list, 'ae_test')

    return
