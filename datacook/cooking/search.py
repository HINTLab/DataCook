"""Sample-wise fingerprint search and its stopping criteria."""

import numpy as np
import torch
from tqdm import tqdm

from .. import dataset, utils
from ..utils import is_multilabel_task
from .artifacts import add_samplewise_perturbation


def sample_wise_perturbation(args, logger, num_classes, perturbation_path,  noise_generator, trainer, evaluator, model, criterion, optimizer, scheduler, random_noise,random_test_noise, device, ENV):
    """
    Main routine for generating sample-wise perturbations.

    This function iteratively searches for optimal perturbations on a per-sample basis.
    It works by:
        1. Initializing patch coordinates for each training and test image.
        2. Iteratively updating perturbations (fingerprints) for each image, based on the selected attack type:
            - 'datacook'      : DataCook anti-adversarial fingerprints.
            - 'datacook_adv'  : Adversarial variant of DataCook.
            - 'Adv'           : Standard adversarial attack.
        3. Evaluating stopping conditions based on error rate or a maximum number of iterations.
        4. Saving final perturbations to disk for deployment.

    This method forms the core step for embedding sample-specific perturbations into the dataset.
    """
    # ---------------------------
    # 1. Prepare dataset loaders
    # ---------------------------
    datasets_generator = dataset.DatasetGenerator(train_batch_size=args.train_batch_size,
                                                  eval_batch_size=args.eval_batch_size,
                                                  train_data_type=args.train_data_type,
                                                  train_data_path=args.train_data_path,
                                                  test_data_type=args.test_data_type,
                                                  test_data_path=args.test_data_path,
                                                  recover_test_data_path=args.recover_test_data_path,
                                                  recover_test_data_type=args.recover_test_data_type,
                                                  num_of_workers=args.num_of_workers,
                                                  seed=args.seed, no_train_augments=True,
                                                  high_resolution=args.high_resolution)


    data_loader = datasets_generator.getDataLoader(train_shuffle=False, train_drop_last=False)
    mask_cord_list, test_mask_cord_list = [], []
    train_loader = data_loader['train_dataset']
    test_loader = data_loader['test_dataset']

    # ---------------------------
    # 2. Generate patch coordinates for each image
    # ---------------------------
    for ds, noise, cord_list in [(train_loader, random_noise, mask_cord_list),
                                (test_loader, random_test_noise, test_mask_cord_list)]:
        idx = 0
        for images, _ in ds:
            for image in images:
                if image.ndim == 4:
                    patch_cord, _ = noise_generator._patch_noise_to_3d_img(
                        noise[idx], image.shape, args.patch_location)
                else:
                    patch_cord, _ = noise_generator._patch_noise_extend_to_img(
                        noise[idx], image.shape, args.patch_location)
                cord_list.append(patch_cord)
                idx += 1

    # ---------------------------
    # 3. Iterative perturbation search loop
    # ---------------------------
    condition = True
    step_count = 0
    while condition:
        logger.info('=' * 20 + 'Searching Samplewise Perturbation' + '=' * 20)
        logger.info(f'Perturbation Search Iteration {step_count + 1}')

        for _, loader, fingerprint, cords in tqdm([('train', train_loader, random_noise, mask_cord_list),
                                        ('test', test_loader, random_test_noise, test_mask_cord_list)]):
            idx = 0
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                if labels.ndim > 1 and labels.shape[1] == 1:
                    labels = torch.squeeze(labels, 1).long()
                batch_fingerprint, start_idx = [], idx

                for i, image in enumerate(images):
                    patch = fingerprint[idx]
                    if isinstance(patch, np.ndarray):
                        patch = torch.tensor(patch)
                    mask = torch.zeros_like(image, device='cpu')
                    if image.ndim == 4:
                        x1, x2, y1, y2, z1, z2 = cords[idx]
                        mask[:, x1:x2, y1:y2, z1:z2] = patch
                    else:
                        x1, x2, y1, y2 = cords[idx]
                        mask[:, x1:x2, y1:y2] = patch
                    batch_fingerprint.append(mask)
                    idx += 1

                batch_fingerprint = torch.stack(batch_fingerprint).to(device)
                model.eval()

                for param in model.parameters():
                    param.requires_grad = False
                if args.attack_type == 'datacook':
                    _, delta = noise_generator.datacook_v1(images, labels, model, optimizer, criterion, random_noise= batch_fingerprint)
                elif args.attack_type == 'datacook_adv':
                    _, delta = noise_generator.datacook_adv(images, labels, model, optimizer, criterion, random_noise = batch_fingerprint)
                elif args.attack_type == 'Adv':
                    _, delta = noise_generator.Adv_attack(images, labels, model, optimizer, criterion, random_noise=batch_fingerprint)
                else:
                    raise ValueError(f"Unknown attack type {args.attack_type}")

                for i, d in enumerate(delta):
                    cord = cords[start_idx + i]
                    if d.ndim == 4:
                        x1, x2, y1, y2, z1, z2 = cord
                        d_patch = d[:, x1:x2, y1:y2, z1:z2]
                    else:
                        x1, x2, y1, y2 = cord
                        d_patch = d[:, x1:x2, y1:y2]
                    fingerprint[start_idx + i] = d_patch.detach().cpu()

        # ---------------------------
        # 4. Evaluate stopping conditions
        # ---------------------------
        loss_avg, error_rate = samplewise_perturbation_eval(args, random_noise, random_test_noise, data_loader, model, device, eval_target='train_dataset',
                                                            mask_cord_list=mask_cord_list)
        logger.info('Loss: {:.4f} Acc: {:.2f}%'.format(loss_avg, 100 - error_rate*100))
        step_count+=1
        if torch.is_tensor(random_noise):
            random_noise = random_noise.detach()
            random_test_noise = random_test_noise.detach()
            ENV['random_noise'] = random_noise
            ENV['random_test_noise'] = random_test_noise
        if args.attack_type == 'datacook':
            condition = (step_count <= 5) and (error_rate > args.universal_stop_error)
        elif args.attack_type == 'Adv':
            condition =  (step_count <= 5) and (error_rate < args.universal_stop_error)
        elif args.attack_type == 'datacook_adv':
            condition = (step_count <= 5) and (error_rate < args.universal_stop_error)

    # ---------------------------
    # 5. Save final sample-wise perturbations
    # ---------------------------
    add_samplewise_perturbation(args, logger, num_classes, perturbation_path, random_noise, random_test_noise, data_loader, device, mask_cord_list=mask_cord_list, test_mask_cord_list= test_mask_cord_list)

    return random_noise, random_test_noise


def sample_wise_perturbation_min_min(args, logger, num_classes, perturbation_path, noise_generator, trainer, evaluator, model, criterion, optimizer, scheduler, random_noise,random_test_noise, device, ENV):
    """
    Adapted from https://github.com/HanxunH/Unlearnable-Examples
    Implements sample-wise perturbation search for EM and EM-Pseudo attacks.
    The goal is to iteratively update noise patterns for each training and test sample
    until the target error condition is reached.
    """

    datasets_generator = dataset.DatasetGenerator(train_batch_size=args.train_batch_size,
                                                  eval_batch_size=args.eval_batch_size,
                                                  train_data_type=args.train_data_type,
                                                  train_data_path=args.train_data_path,
                                                  test_data_type=args.test_data_type,
                                                  test_data_path=args.test_data_path,
                                                  recover_test_data_path=args.recover_test_data_path,
                                                  recover_test_data_type=args.recover_test_data_type,
                                                  num_of_workers=args.num_of_workers,
                                                  seed=args.seed, no_train_augments=True,
                                                  high_resolution=args.high_resolution)


    data_loader = datasets_generator.getDataLoader(train_shuffle=False, train_drop_last=False)
    mask_cord_list = []
    test_mask_cord_list = []

    idx = 0
    for images, labels in data_loader['train_dataset']:
        for i, (image, label) in enumerate(zip(images, labels)):
            noise = random_noise[idx]
            mask_cord, _ = noise_generator._patch_noise_extend_to_img(noise, image_size=image.shape, patch_location=args.patch_location)
            mask_cord_list.append(mask_cord)
            idx += 1

    idx = 0
    for images, labels in data_loader['test_dataset']:
        for i, (image, label) in enumerate(zip(images, labels)):
            test_noise = random_test_noise[idx]
            mask_cord, _ = noise_generator._patch_noise_extend_to_img(test_noise, image_size=image.shape, patch_location=args.patch_location)
            test_mask_cord_list.append(mask_cord)
            idx += 1

    condition = True
    train_idx = 0

    data_iter = iter(data_loader['train_dataset'])
    number_attack = 0
    while condition:
        if (args.attack_type == 'EM' or args.attack_type == 'EM-Pseudo') and not args.load_model:
            for j in tqdm(range(0, args.train_step), total=args.train_step):
                try:
                    (images, labels) = next(data_iter)
                except:
                    train_idx = 0
                    data_iter = iter(data_loader['train_dataset'])
                    (images, labels) = next(data_iter)

                images, labels = images.to(device), labels.to(device)

                if args.train_data_type == 'PathMNIST' or args.train_data_type == 'DermaMNIST' or args.train_data_type == 'OCTMNIST' or args.train_data_type == 'PneumoniaMNIST' or args.train_data_type == 'RetinaMNIST' or  args.train_data_type == 'BreastMNIST' or args.train_data_type == 'BloodMNIST' or args.train_data_type == 'TissueMNIST' or args.train_data_type == 'OrganAMNIST' or args.train_data_type == 'OrganCMNIST' or args.train_data_type == 'OrganSMNIST':
                    labels = torch.squeeze(labels, 1).long().to(device)

                # Add Sample-wise Noise to each sample
                for i, (image, label) in enumerate(zip(images, labels)):
                    sample_noise = random_noise[train_idx]
                    c, h, w = image.shape[0], image.shape[1], image.shape[2]
                    mask = np.zeros((c, h, w), np.float32)
                    x1, x2, y1, y2 = mask_cord_list[train_idx]
                    if type(sample_noise) is np.ndarray:
                        mask[:, x1: x2, y1: y2] = sample_noise
                    else:
                        mask[:, x1: x2, y1: y2] = sample_noise.cpu().numpy()
                    # mask[:, x1: x2, y1: y2] = sample_noise.cpu().numpy()
                    sample_noise = torch.from_numpy(mask).to(device)
                    images[i] = images[i] + sample_noise
                    train_idx += 1

                model.train()
                for param in model.parameters():
                    param.requires_grad = True
                trainer.train_batch(images, labels, model, optimizer)

        # Search For Noise
        idx = 0
        for i, (images, labels) in tqdm(enumerate(data_loader['train_dataset']), total=len(data_loader['train_dataset'])):
            images, labels, model = images.to(device), labels.to(device), model.to(device)

            if args.train_data_type == 'PathMNIST' or args.train_data_type == 'DermaMNIST' or args.train_data_type == 'OCTMNIST' or args.train_data_type == 'PneumoniaMNIST' or args.train_data_type == 'RetinaMNIST' or  args.train_data_type == 'BreastMNIST' or args.train_data_type == 'BloodMNIST' or args.train_data_type == 'TissueMNIST' or args.train_data_type == 'OrganAMNIST' or args.train_data_type == 'OrganCMNIST' or args.train_data_type == 'OrganSMNIST':
                labels = torch.squeeze(labels, 1).long().to(device)
            # Add Sample-wise Noise to each sample
            batch_noise, batch_start_idx = [], idx
            for i, (image, label) in enumerate(zip(images, labels)):
                sample_noise = random_noise[idx]

                c, h, w = image.shape[0], image.shape[1], image.shape[2]
                mask = np.zeros((c, h, w), np.float32)

                x1, x2, y1, y2 = mask_cord_list[idx]
                if type(sample_noise) is np.ndarray:
                    mask[:, x1: x2, y1: y2] = sample_noise
                else:
                    mask[:, x1: x2, y1: y2] = sample_noise.cpu().numpy()

                sample_noise = torch.from_numpy(mask).to(device)

                batch_noise.append(sample_noise)
                idx += 1

            # Update sample-wise perturbation
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            batch_noise = torch.stack(batch_noise).to(device)
            if args.attack_type == 'EM':
                perturb_img, eta = noise_generator.EM_attack(images, labels, model, optimizer, criterion, random_noise=batch_noise)
            elif args.attack_type == 'EM-Pseudo':
                perturb_img, eta = noise_generator.datacook_v1(images, labels, model, optimizer, criterion, random_noise=batch_noise)
            else:
                raise ValueError('Invalid attack')

            for i, delta in enumerate(eta):
                x1, x2, y1, y2 = mask_cord_list[batch_start_idx+i]
                delta = delta[:, x1: x2, y1: y2]
                if torch.is_tensor(random_noise):
                    random_noise[batch_start_idx+i] = delta.detach().cpu().clone()
                else:
                    random_noise[batch_start_idx+i] = delta.detach().cpu().numpy()

       # Search For test Noise
        idx = 0
        for i, (images, labels) in tqdm(enumerate(data_loader['test_dataset']), total=len(data_loader['test_dataset'])):
            images, labels, model = images.to(device), labels.to(device), model.to(device)

            if args.train_data_type == 'PathMNIST' or args.train_data_type == 'DermaMNIST' or args.train_data_type == 'OCTMNIST' or args.train_data_type == 'PneumoniaMNIST' or args.train_data_type == 'RetinaMNIST' or  args.train_data_type == 'BreastMNIST' or args.train_data_type == 'BloodMNIST' or args.train_data_type == 'TissueMNIST' or args.train_data_type == 'OrganAMNIST' or args.train_data_type == 'OrganCMNIST' or args.train_data_type == 'OrganSMNIST':
                labels = torch.squeeze(labels, 1).long().to(device)

            # Add Sample-wise Noise to each sample
            batch_test_noise, batch_test_start_idx = [], idx
            for i, (image, label) in enumerate(zip(images, labels)):
                sample_noise = random_test_noise[idx]
                c, h, w = image.shape[0], image.shape[1], image.shape[2]
                mask = np.zeros((c, h, w), np.float32)
                x1, x2, y1, y2 = mask_cord_list[idx]
                if type(sample_noise) is np.ndarray:
                    mask[:, x1: x2, y1: y2] = sample_noise
                else:
                    mask[:, x1: x2, y1: y2] = sample_noise.cpu().numpy()
                sample_noise = torch.from_numpy(mask).to(device)
                batch_test_noise.append(sample_noise)
                idx += 1

            # Update sample-wise perturbation
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            batch_test_noise = torch.stack(batch_test_noise).to(device)
            if args.attack_type == 'EM':
                perturb_img, eta = noise_generator.EM_attack(images, labels, model, optimizer, criterion, random_noise=batch_test_noise)
            elif args.attack_type == 'EM-Pseudo':
                perturb_img, eta = noise_generator.datacook_v1(images, labels, model, optimizer, criterion, random_noise=batch_test_noise)
            else:
                raise ValueError('Invalid attack')

            for i, delta in enumerate(eta):
                x1, x2, y1, y2 = test_mask_cord_list[batch_test_start_idx+i]
                delta = delta[:, x1: x2, y1: y2]
                if torch.is_tensor(random_test_noise):
                    random_test_noise[batch_test_start_idx+i] = delta.detach().cpu().clone()
                else:
                    random_test_noise[batch_test_start_idx+i] = delta.detach().cpu().numpy()

        # Eval termination conditions
        loss_avg, error_rate = samplewise_perturbation_eval(args, random_noise, random_test_noise, data_loader, model, device, eval_target='train_dataset',
                                                            mask_cord_list=mask_cord_list)
        logger.info('Loss: {:.4f} Acc: {:.2f}%'.format(loss_avg, 100 - error_rate*100))
        number_attack+=1
        if torch.is_tensor(random_noise):
            random_noise = random_noise.detach()
            random_test_noise = random_test_noise.detach()
            ENV['random_noise'] = random_noise
            ENV['random_test_noise'] = random_test_noise
        if args.attack_type == 'EM':
            condition = error_rate > args.universal_stop_error
        elif args.attack_type == 'EM-Pseudo':
            condition = (number_attack <= 5) and (error_rate > args.universal_stop_error)

    add_samplewise_perturbation(args, logger, num_classes, perturbation_path, random_noise, random_test_noise, data_loader, device, mask_cord_list=mask_cord_list, test_mask_cord_list=test_mask_cord_list)

    return random_noise, random_test_noise


def samplewise_perturbation_eval(args, random_noise, random_test_noise, data_loader, model, device, eval_target='train_dataset', mask_cord_list=[]):
    loss_meter = utils.AverageMeter()
    err_meter = utils.AverageMeter()

    model = model.to(device)
    idx = 0

    def _ensure_labels_shape(name, labels):
        if labels.ndim > 1 and labels.shape[1] == 1:
            return torch.squeeze(labels, 1).long()
        return labels

    for i, (images, labels) in enumerate(data_loader[eval_target]):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        labels = _ensure_labels_shape(eval_target, labels).to(device)

        if random_noise is not None:
            for j, (image, label) in enumerate(zip(images, labels)):
                if not torch.is_tensor(random_noise):
                    sample_noise = torch.tensor(random_noise[idx]).to(device)
                else:
                    sample_noise = random_noise[idx].to(device)
                mask = torch.zeros_like(image)
                if image.ndim == 4:
                    x1, x2, y1, y2, z1, z2 = mask_cord_list[idx]
                    mask[:, x1:x2, y1:y2, z1:z2] = sample_noise
                else:
                    x1, x2, y1, y2 = mask_cord_list[idx]
                    mask[:, x1:x2, y1:y2] = sample_noise
                sample_noise = mask
                images[j] = images[j] + sample_noise
                idx += 1

        pred = model(images)
        if is_multilabel_task(getattr(args, 'task_type', None)):
            targets = labels.float()
            if pred.shape != targets.shape:
                raise ValueError(
                    f'Multi-label target/logit shapes must match; got {targets.shape} and {pred.shape}.'
                )
            predicted = torch.sigmoid(pred) >= 0.5
            err = (~predicted.eq(targets.bool()).all(dim=1)).float().sum()
            loss = torch.nn.BCEWithLogitsLoss()(pred, targets)
        else:
            err = (pred.data.max(1)[1] != labels.data).float().sum()
            loss = torch.nn.CrossEntropyLoss()(pred, labels)
        loss_meter.update(loss.item(), len(labels))
        err_meter.update(err / len(labels))

    return loss_meter.avg, err_meter.avg
