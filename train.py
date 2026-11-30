import argparse
import datetime
import os
import shutil
import time
import random
import numpy as np
import torch
from datacook import dataset, utils
from datacook.evaluator import Evaluator
from datacook.trainer import Trainer


# General Options
parser = argparse.ArgumentParser(description='Train and evaluate a DataCook classifier.')
parser.add_argument('--seed', type=int, default=42, help='seed')
parser.add_argument('--version', type=str, default="resnet18")
parser.add_argument('--exp_name', type=str, default="test_exp")
parser.add_argument('--config_path', required=True, help='Directory containing the YAML for --version')
parser.add_argument('--load_model', action='store_true', default=False)
parser.add_argument('--data_parallel', action='store_true', default=False)
parser.add_argument('--train', action='store_true', default=False)
parser.add_argument('--save_frequency', default=-1, type=int)
parser.add_argument('--deterministic', action='store_true', default=False,
                    help='Use deterministic PyTorch algorithms for reproducible multi-seed runs')
parser.add_argument('--export_predictions_dir', type=str, default='',
                    help='Directory for prediction NPZ files')
parser.add_argument('--evaluation_role', choices=['clean', 'protected'], default='protected',
                    help='Export clean or authorized/unauthorized prediction names')
# Datasets Options
parser.add_argument('--train_face', action='store_true', default=False)
parser.add_argument('--train_portion', default=1.0, type=float)
parser.add_argument('--train_batch_size', default=32, type=int, help='perturb step size')
parser.add_argument('--eval_batch_size', default=32, type=int, help='perturb step size')
parser.add_argument('--num_of_workers', default=8, type=int, help='workers for loader')
parser.add_argument('--train_data_type', type=str, default='CIFAR10')
parser.add_argument('--test_data_type', type=str, default='CIFAR10')
parser.add_argument('--recover_test_data_type', type=str, default='CIFAR10')
parser.add_argument('--train_data_path', type=str, default='../datasets')
parser.add_argument('--test_data_path', type=str, default='../datasets')
parser.add_argument('--recover_test_data_path', type=str, default='../datasets')
parser.add_argument('--high_resolution', action='store_true', default=False,
                    help='Load the official 224x224 MedMNIST+ split')
args = parser.parse_args()

# Set up Experiments
if args.exp_name == '':
    args.exp_name = 'exp_' + datetime.datetime.now()

exp_path = os.path.join(args.exp_name, args.version)
log_file_path = os.path.join(exp_path, args.version)
checkpoint_path = os.path.join(exp_path, 'checkpoints')
checkpoint_path_file = os.path.join(checkpoint_path, args.version)
utils.build_dirs(exp_path)
utils.build_dirs(checkpoint_path)
logger = utils.setup_logger(name=args.version, log_file=log_file_path + ".log")

# CUDA Options
logger.info("PyTorch Version: %s" % (torch.__version__))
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
    device_list = [torch.cuda.get_device_name(i) for i in range(0, torch.cuda.device_count())]
    logger.info("GPU List: %s" % (device_list))
else:
    device = torch.device('cpu')

# Load Exp Configs
config_file = os.path.join(args.config_path, args.version)+'.yaml'
config = utils.load_training_config(config_file)
config.set_immutable()
for key in config:
    logger.info("%s: %s" % (key, config[key]))
shutil.copyfile(config_file, os.path.join(exp_path, args.version+'.yaml'))


def train(starting_epoch, model, optimizer, scheduler, criterion, trainer, evaluator, ENV, data_loader):
    for epoch in range(starting_epoch, config.epochs):
        logger.info("")
        logger.info("="*20 + "Training Epoch %d" % (epoch) + "="*20)

        # Train
        ENV['global_step'] = trainer.train(epoch, model, criterion, optimizer)
        ENV['train_history'].append(trainer.acc_meters.avg*100)
        scheduler.step()

        # Eval
        logger.info("="*20 + "Eval Epoch %d" % (epoch) + "="*20)
        is_best = False
        if not args.train_face:
            evaluator.eval(epoch, model)
            payload = ('Eval Loss:%.4f\tEval acc: %.2f' % (evaluator.loss_meters.avg, evaluator.acc_meters.avg*100))
            recover_payload = ('recover Eval Loss:%.4f\trecover Eval acc: %.2f' % (evaluator.recover_loss_meters.avg, evaluator.recover_acc_meters.avg*100))
            logger.info(payload)
            logger.info(recover_payload)
            ENV['eval_history'].append(evaluator.acc_meters.avg*100)
            ENV['curren_acc'] = evaluator.acc_meters.avg*100
            ENV['cm_history'].append(evaluator.confusion_matrix.cpu().numpy().tolist())

            ENV['recover_eval_history'].append(evaluator.recover_acc_meters.avg*100)
            ENV['recover_curren_acc'] = evaluator.recover_acc_meters.avg*100
            ENV['recover_cm_history'].append(evaluator.recover_confusion_matrix.cpu().numpy().tolist())
            # Reset Stats
            trainer._reset_stats()
            evaluator._reset_stats()
        else:
            pass

        # Save Model
        target_model = model.module if args.data_parallel else model
        utils.save_model(ENV=ENV,
                        epoch=epoch,
                        model=target_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        is_best=is_best,
                        filename=checkpoint_path_file)
        logger.info('Model Saved at %s', checkpoint_path_file)

        if args.save_frequency > 0 and epoch % args.save_frequency == 0:
            filename = checkpoint_path_file + '_epoch%d' % (epoch)
            utils.save_model(ENV=ENV,
                            epoch=epoch,
                            model=target_model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            filename=filename)
            logger.info('Model Saved at %s', filename)

    return


def main():
    model = config.model().to(device)
    datasets_generator = config.dataset(train_data_type=args.train_data_type,
                                        train_data_path=args.train_data_path,
                                        test_data_type=args.test_data_type,
                                        test_data_path=args.test_data_path,
                                        recover_test_data_path=args.recover_test_data_path, 
                                        recover_test_data_type=args.recover_test_data_type,
                                        train_batch_size=args.train_batch_size,
                                        eval_batch_size=args.eval_batch_size,
                                        num_of_workers=args.num_of_workers,
                                        seed=args.seed,
                                        high_resolution=args.high_resolution)
                                        
    logger.info('Training Dataset: %s' % str(datasets_generator.datasets['train_dataset']))
    logger.info('Test Dataset: %s' % str(datasets_generator.datasets['test_dataset']))
    logger.info('Recover Test Dataset: %s' % str(datasets_generator.datasets['recover_test_dataset']))

    data_loader = datasets_generator.getDataLoader()
    train_target = 'train_dataset'

    logger.info("param size = %fMB", utils.count_parameters_in_MB(model))
    optimizer = config.optimizer(model.parameters())
    scheduler = config.scheduler(optimizer)
    criterion = config.criterion()
    trainer = Trainer(criterion, data_loader, logger, config, args.test_data_type, target=train_target)
    evaluator = Evaluator(data_loader, logger, config, args.test_data_type)

    starting_epoch = 0
    ENV = {'global_step': 0,
           'best_acc': 0.0,
           'curren_acc': 0.0,
           'recover_curren_acc': 0.0,
           'best_pgd_acc': 0.0,
           'train_history': [],
           'eval_history': [],
           'recover_eval_history': [],
           'pgd_eval_history': [],
           'genotype_list': [],
           'cm_history': [],
           'recover_cm_history': []}

    if args.load_model:
        checkpoint = utils.load_model(filename=checkpoint_path_file,
                                     model=model,
                                     optimizer=optimizer,
                                     alpha_optimizer=None,
                                     scheduler=scheduler)
        starting_epoch = checkpoint['epoch']
        ENV = checkpoint['ENV']
        trainer.global_step = ENV['global_step']
        logger.info("File %s loaded!" % (checkpoint_path_file))

    if args.data_parallel:
        model = torch.nn.DataParallel(model)

    if args.train:
        train(starting_epoch, model, optimizer, scheduler, criterion, trainer, evaluator, ENV, data_loader)

    if args.export_predictions_dir:
        logger.info('Running final prediction export for role=%s', args.evaluation_role)
        evaluator._reset_stats()
        evaluator.eval(0, model)
        if args.evaluation_role == 'clean':
            evaluator.save_predictions(os.path.join(args.export_predictions_dir, 'clean.npz'))
        else:
            evaluator.save_predictions(os.path.join(args.export_predictions_dir, 'unauthorized_raw.npz'))
            evaluator.save_predictions(
                os.path.join(args.export_predictions_dir, 'authorized_cooked.npz'),
                recover=True)


if __name__ == '__main__':
    for arg in vars(args):
        logger.info("%s: %s" % (arg, getattr(args, arg)))
    start = time.time()
    main()
    end = time.time()
    cost = (end - start) / 86400
    payload = "Running Cost %.2f Days \n" % cost
    logger.info(payload)
