"""Command-line workflow for generating fingerprinted MedMNIST splits."""

import argparse
import datetime
import os
import random
import shutil

import numpy as np
import torch
from medmnist import INFO

from .. import dataset, utils
from ..evaluator import Evaluator
from ..fingerprints import PerturbationTool
from ..trainer import Trainer
from ..utils import is_multilabel_task
from .artifacts import check_ssim, save_pseudo_label_artifacts
from .search import sample_wise_perturbation, sample_wise_perturbation_min_min
from .surrogate import train_surrogate


def parse_args():
    """
    Parse command-line arguments for experimental configuration.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description='Fingerprint Framework')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--version', type=str, default="resnet18", help='Model version name')
    parser.add_argument('--exp_name', type=str, default="test_exp", help='Experiment name')
    parser.add_argument('--config_path', required=True, help='Directory containing the YAML for --version')
    parser.add_argument('--load_model', action='store_true', help='Whether to load pretrained model')
    parser.add_argument('--data_parallel', action='store_true', help='Use DataParallel for multi-GPU')
    parser.add_argument('--deterministic', action='store_true',
                        help='Use deterministic PyTorch algorithms for reproducible multi-seed runs')
    parser.add_argument('--export_predictions_dir', type=str, default='',
                        help='Save clean surrogate predictions as NPZ')

    # Dataset options
    parser.add_argument('--train_batch_size', type=int, default=128)
    parser.add_argument('--eval_batch_size', type=int, default=128)
    parser.add_argument('--num_of_workers', type=int, default=8)
    parser.add_argument('--train_data_type', type=str, default='PathMNIST')
    parser.add_argument('--train_data_path', type=str, default='../datasets')
    parser.add_argument('--test_data_type', type=str, default='PathMNIST')
    parser.add_argument('--test_data_path', type=str, default='../datasets')
    parser.add_argument('--recover_test_data_type', type=str, default='PathMNIST')
    parser.add_argument('--recover_test_data_path', type=str, default='../datasets')
    parser.add_argument('--high_resolution', action='store_true',
                        help='Load the official 224x224 MedMNIST+ split')

    # fingerprint options
    parser.add_argument('--universal_stop_error', type=float, default=0.5)
    parser.add_argument('--train_step', default=10, type=int, help='Number of training steps for each epoch, only for EM-Pseudo and EM')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--attack_type', type=str, default='datacook', choices=['EM', 'Adv', 'random', 'lsp', 'datacook', 'datacook_adv', 'EM-Pseudo'], help='Attack type')
    parser.add_argument('--patch_location', type=str, default='center', choices=['center', 'random'])
    parser.add_argument('--noise_shape', type=int, nargs='+', default=[10, 3, 32, 32])
    parser.add_argument('--test_noise_shape', type=int, nargs='+', default=[10, 3, 32, 32])
    parser.add_argument('--epsilon', type=float, default=8, help='Max size of fingerprint')
    parser.add_argument('--epsilon_scale', choices=['pixel', 'unit'], default='pixel',
                        help='Interpret epsilon/step_size in 0-255 pixel units (legacy) or directly in [0,1] units')
    parser.add_argument('--num_steps', type=int, default=1, help='Number of PGD steps')
    parser.add_argument('--step_size', type=float, default=0.8, help='Step size for PGD')

    return parser.parse_args()


def setup_environment(args):
    """
    Setup experiment directories, logger, and device.

    Args:
        args (argparse.Namespace): Parsed arguments.

    Returns:
        tuple: exp_path, checkpoint_path, fingerprint_path, logger, device, num_classes
    """
    # Pixel units use 8 for 8/255. For inputs already in [0, 1], use unit scale.
    if args.epsilon_scale == 'pixel':
        args.epsilon /= 255.0
        args.step_size /= 255.0
    if args.epsilon < 0 or args.epsilon > 1:
        raise ValueError('Normalized epsilon must be in [0, 1].')
    if args.step_size <= 0:
        raise ValueError('step_size must be positive.')

    # Setup experiment directories
    if args.exp_name == '':
        args.exp_name = 'exp_' + datetime.datetime.now()
    exp_path = os.path.join(args.exp_name, args.version)
    os.makedirs(exp_path, exist_ok=True)

    checkpoint_path = os.path.join(exp_path, 'checkpoints')
    fingerprint_path = os.path.join(exp_path, 'fingerprint')
    os.makedirs(checkpoint_path, exist_ok=True)
    os.makedirs(fingerprint_path, exist_ok=True)

    # Setup logger
    logger = utils.setup_logger(name=args.version, log_file=os.path.join(exp_path, args.version + ".log"))

    # Setup device
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.deterministic and hasattr(torch, 'use_deterministic_algorithms'):
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = not args.deterministic
        torch.backends.cudnn.deterministic = args.deterministic
        device = torch.device('cuda')
        logger.info("Using GPU: %s", torch.cuda.get_device_name(0))
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")

    # Log basic info
    logger.info("Experiment Path: %s", exp_path)
    logger.info("PyTorch Version: %s", torch.__version__)

    # Get number of classes from MedMNIST info
    info = INFO[args.train_data_type.lower()]
    num_classes = len(info['label'])
    args.task_type = 'multilabel' if is_multilabel_task(info.get('task')) else None

    return exp_path, checkpoint_path, fingerprint_path, logger, device, num_classes


def main():
    """
    Main entry point for fingerprint generation.
    Initializes dataset, model, optimizer, and starts the fingerprint process.
    """
    args = parse_args()
    exp_path, ckpt_path, fingerprint_path, logger, device, num_classes = setup_environment(args)

    # Load configuration
    config_file = os.path.join(args.config_path, args.version + '.yaml')
    config = utils.load_training_config(config_file)
    config_task = getattr(config, 'task_type', None)
    if args.task_type == 'multilabel' and not is_multilabel_task(config_task):
        raise ValueError(
            f'{args.train_data_type} is multi-label but {config_file} does not set task_type: multilabel.'
        )
    config.set_immutable()
    shutil.copyfile(config_file, os.path.join(exp_path, args.version + '.yaml'))

    datasets_generator = dataset.DatasetGenerator(train_batch_size=args.train_batch_size,
                                                  eval_batch_size=args.eval_batch_size,
                                                  train_data_type=args.train_data_type,
                                                  train_data_path=args.train_data_path,
                                                  test_data_type=args.test_data_type,
                                                  test_data_path=args.test_data_path,
                                                  recover_test_data_path=args.recover_test_data_path,
                                                  recover_test_data_type=args.recover_test_data_type,
                                                  num_of_workers=args.num_of_workers,
                                                  seed=args.seed,
                                                  high_resolution=args.high_resolution)


    data_loader = datasets_generator.getDataLoader(train_shuffle=False, train_drop_last=False)
    model = config.model().to(device)

    logger.info("param size = %fMB", utils.count_parameters_in_MB(model))
    optimizer = config.optimizer(model.parameters())
    scheduler = config.scheduler(optimizer)
    criterion = config.criterion()

    trainer = Trainer(criterion, data_loader, logger, config, args.train_data_type, target='train_dataset')
    evaluator = Evaluator(data_loader, logger, config, args.train_data_type)

    ENV = {'global_step': 0,
           'best_acc': 0.0,
           'curren_acc': 0.0,
           'best_pgd_acc': 0.0,
           'train_history': [],
           'eval_history': [],
           'pgd_eval_history': [],
           'genotype_list': []}

    if args.data_parallel:
        model = torch.nn.DataParallel(model)

    if args.load_model:
        checkpoint_path_file = os.path.join(ckpt_path, f"{args.version}_{config.epochs}.pth")
        checkpoint = utils.load_model(filename=checkpoint_path_file,
                                     model=model,
                                     optimizer=optimizer,
                                     alpha_optimizer=None,
                                     scheduler=scheduler)
        ENV = checkpoint['ENV']
        trainer.global_step = ENV['global_step']
        logger.info("File %s loaded!" % (checkpoint_path_file))

    noise_generator = PerturbationTool(epsilon=args.epsilon,
                                               num_steps=args.num_steps,
                                               step_size=args.step_size)

    random_noise = torch.zeros(*args.noise_shape)
    random_test_noise = torch.zeros(*args.test_noise_shape)

    if args.attack_type == 'random':
        noise = noise_generator.random_noise(noise_shape=args.noise_shape)
        test_noise = noise_generator.random_noise(noise_shape=args.test_noise_shape)

    elif args.attack_type == 'lsp':
        noise, test_noise =  noise_generator.synthetic_perturbations(args.train_data_type, datasets_generator.datasets['train_dataset'], datasets_generator.datasets['test_dataset'])
        check_ssim(noise, test_noise, data_loader, num_classes, fingerprint_path, device, logger)

    elif args.attack_type in ['datacook', 'datacook_adv', 'Adv']:

        train_surrogate(args, config, logger, model, optimizer, scheduler, criterion, trainer, evaluator, ENV, ckpt_path)
        evaluator._reset_stats()
        evaluator.eval_model(0, model)
        payload = ('Eval Loss:%.4f\tEval acc: %.2f' % (evaluator.loss_meters.avg, evaluator.acc_meters.avg*100))
        logger.info(payload)
        if args.attack_type in ['datacook', 'datacook_adv']:
            save_pseudo_label_artifacts(model, data_loader, exp_path, device, logger)
        if args.export_predictions_dir:
            evaluator.save_predictions(os.path.join(args.export_predictions_dir, 'clean.npz'))
        noise,test_noise = sample_wise_perturbation(args, logger, num_classes, fingerprint_path, noise_generator, trainer, evaluator, model, criterion, optimizer, scheduler, random_noise,random_test_noise, device, ENV)

    elif args.attack_type == 'EM' or args.attack_type == 'EM-Pseudo':
        if args.attack_type == 'EM-Pseudo':
            save_pseudo_label_artifacts(model, data_loader, exp_path, device, logger)
        noise,test_noise = sample_wise_perturbation_min_min(args, logger, num_classes, fingerprint_path, noise_generator, trainer, evaluator, model, criterion, optimizer, scheduler, random_noise,random_test_noise, device, ENV)

    else:
        raise NotImplementedError(f'Attack type {args.attack_type!r} is not implemented')

    torch.save(noise, os.path.join(args.exp_name, 'perturbation.pt'))
    logger.info(noise)
    logger.info(noise.shape)
    logger.info('Noise saved at %s' % (os.path.join(args.exp_name, 'perturbation.pt')))

    torch.save(test_noise, os.path.join(args.exp_name, 'test_perturbation.pt'))
    logger.info(test_noise)
    logger.info(test_noise.shape)
    logger.info('Test noise saved at %s' % (os.path.join(args.exp_name, 'test_perturbation.pt')))
    return
