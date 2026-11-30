"""Train or reload the surrogate used during fingerprint generation."""

import os

import torch

from .. import utils


def train_surrogate(args, config, logger, model, optimizer, scheduler, criterion, trainer, evaluator, ENV, ckpt_path):
    """
    Pretrain the model to extract robust data features.
    If the pretrain checkpoint exists, load it and evaluate once.
    Otherwise, run the pretraining loop and save after each epoch.
    """
    model_file = os.path.join(ckpt_path, f"{args.version}_{config.epochs}.pth")
    logger.info('Model Saved at %s', model_file)

    starting_epoch = 0
    if os.path.exists(model_file):
        logger.info("Loading model from %s", model_file)
        model_device = next(model.parameters()).device
        checkpoint = torch.load(model_file, map_location=model_device)
        model.load_state_dict(checkpoint['model_state_dict'])
        if checkpoint.get('optimizer_state_dict') is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint.get('scheduler_state_dict') is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        starting_epoch = int(checkpoint.get('epoch', 0))
        if 'ENV' in checkpoint:
            ENV.update(checkpoint['ENV'])
            trainer.global_step = ENV.get('global_step', trainer.global_step)
        logger.info("Resuming surrogate training from epoch %d/%d", starting_epoch, config.epochs)

    if starting_epoch >= config.epochs:
        logger.info("Evaluating model without fine-tuning...")
        evaluator._reset_stats()
        evaluator.eval_model(0, model)
        payload = ('Eval Loss:%.4f\tEval acc: %.2f' % (evaluator.loss_meters.avg, evaluator.acc_meters.avg*100))
        logger.info(payload)
        return

    logger.info("Starting or continuing training process...")
    for epoch in range(starting_epoch, config.epochs):
        logger.info("")
        logger.info("="*20 + "Training Epoch %d" % (epoch) + "="*20)

        ENV['global_step'] = trainer.train_model(epoch, model, criterion, optimizer)
        ENV['train_history'].append(trainer.acc_meters.avg*100)
        scheduler.step()

        logger.info("="*20 + "Eval Epoch %d" % (epoch) + "="*20)
        evaluator.eval_model(epoch, model)
        payload = ('Eval Loss:%.4f\tEval acc: %.2f' % (evaluator.loss_meters.avg, evaluator.acc_meters.avg*100))
        logger.info(payload)
        ENV['eval_history'].append(evaluator.acc_meters.avg*100)
        ENV['curren_acc'] = evaluator.acc_meters.avg*100

        trainer._reset_stats()
        evaluator._reset_stats()

        target_model = model.module if args.data_parallel else model
        utils.save_model(ENV=ENV,
                        epoch=epoch,
                        model=target_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        filename=model_file)
        logger.info('Model Saved at %s', model_file)
    return
