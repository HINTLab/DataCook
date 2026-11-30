"""
Adapted from https://github.com/HanxunH/Unlearnable-Examples.
Implements extended trainer functionality.
"""
import time
import torch
from . import utils

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

class Trainer():
    def __init__(self, criterion, data_loader, logger, config, train_data_type, global_step=0,
                 target='train_dataset'):
        self.criterion = criterion
        self.data_loader = data_loader
        self.logger = logger
        self.config = config
        self.log_frequency = config.log_frequency if config.log_frequency is not None else 100
        self.loss_meters = utils.AverageMeter()
        self.loss_meters_gnet = utils.AverageMeter()
        self.acc_meters = utils.AverageMeter()
        self.acc5_meters = utils.AverageMeter()
        self.global_step = global_step
        self.target = target
        self.train_data_type = train_data_type
        print(self.target)

    @property
    def is_multilabel(self):
        task = str(getattr(self.config, 'task_type', '') or '').replace('-', '').replace('_', '').lower()
        return task == 'multilabel' or isinstance(self.criterion, torch.nn.BCEWithLogitsLoss)

    def _reset_stats(self):
        self.loss_meters = utils.AverageMeter()
        self.acc_meters = utils.AverageMeter()
        self.acc5_meters = utils.AverageMeter()
        self.loss_meters_gnet = utils.AverageMeter()

    def train(self, epoch, model, criterion, optimizer, random_noise=None):
        model.train()
        for i, (images, labels,_) in enumerate(self.data_loader[self.target]):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
  
            if random_noise is not None:
                if self.is_multilabel:
                    raise ValueError('Class-indexed random noise is not defined for multi-label targets.')
                random_noise = random_noise.detach().to(device)
                for i in range(len(labels)):
                    class_index = labels[i].item()
                    images[i] += random_noise[class_index].clone()
                    images[i] = torch.clamp(images[i], 0, 1)
            start = time.time()
            log_payload = self.train_batch(images, labels, model, optimizer)
            end = time.time()
            time_used = end - start
            if self.global_step % self.log_frequency == 0:
                display = utils.log_display(epoch=epoch,
                                           global_step=self.global_step,
                                           time_elapse=time_used,
                                           **log_payload)
                self.logger.info(display)
            self.global_step += 1
        return self.global_step

    def train_model(self, epoch, model, criterion, optimizer, random_noise=None):
        model.train()
        for i, (images, labels) in enumerate(self.data_loader[self.target]):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if labels.ndim > 1 and labels.shape[1] == 1:
                labels = torch.squeeze(labels, 1).long().to(device)
            if random_noise is not None:
                if self.is_multilabel:
                    raise ValueError('Class-indexed random noise is not defined for multi-label targets.')
                random_noise = random_noise.detach().to(device)
                for i in range(len(labels)):
                    class_index = labels[i].item()
                    images[i] += random_noise[class_index].clone()
                    images[i] = torch.clamp(images[i], 0, 1)
            start = time.time()
            log_payload = self.train_batch(images, labels, model, optimizer)
            end = time.time()
            time_used = end - start
            if self.global_step % self.log_frequency == 0:
                display = utils.log_display(epoch=epoch,
                                           global_step=self.global_step,
                                           time_elapse=time_used,
                                           **log_payload)
                self.logger.info(display)
            self.global_step += 1
        return self.global_step

    def train_3d_model(self, epoch, model, criterion, optimizer, random_noise=None):
        model.train()
        for i, (images, labels) in enumerate(self.data_loader[self.target]):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            labels = torch.squeeze(labels, 1).long().to(device)
            if random_noise is not None:
                random_noise = random_noise.detach().to(device)
                for i in range(len(labels)):
                    class_index = labels[i].item()
                    images[i] += random_noise[class_index].clone()
                    images[i] = torch.clamp(images[i], 0, 1)
            start = time.time()
            log_payload = self.train_batch(images, labels, model, optimizer)
            end = time.time()
            time_used = end - start
            if self.global_step % self.log_frequency == 0:
                display = utils.log_display(epoch=epoch,
                                           global_step=self.global_step,
                                           time_elapse=time_used,
                                           **log_payload)
                self.logger.info(display)
            self.global_step += 1
        return self.global_step

    def train_batch(self, images, labels, model, optimizer):
        model.zero_grad()
        optimizer.zero_grad()
        if isinstance(self.criterion, torch.nn.BCEWithLogitsLoss):
            logits = model(images)
            targets = labels.float()
            if targets.shape != logits.shape:
                raise ValueError(
                    f'Multi-label target/logit shapes must match; got {targets.shape} and {logits.shape}.'
                )
            loss = self.criterion(logits, targets)
        elif isinstance(self.criterion, torch.nn.CrossEntropyLoss):
            logits = model(images)
            loss = self.criterion(logits, labels)
        else:
            logits, loss = self.criterion(model, images, labels, optimizer)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
        optimizer.step()
        if isinstance(self.criterion, torch.nn.BCEWithLogitsLoss):
            predicted = torch.sigmoid(logits) >= 0.5
            expected = labels.bool()
            acc = predicted.eq(expected).all(dim=1).float().mean().item()
            acc5 = 1
        elif logits.shape[1] >= 5:
            acc, acc5 = utils.accuracy(logits, labels, topk=(1, 5))
            acc, acc5 = acc.item(), acc5.item()
        else:
            acc, = utils.accuracy(logits, labels, topk=(1,))
            acc, acc5 = acc.item(), 1
        self.loss_meters.update(loss.item(), labels.shape[0])
        self.acc_meters.update(acc, labels.shape[0])
        self.acc5_meters.update(acc5, labels.shape[0])
        payload = {"acc": acc,
                   "acc_avg": self.acc_meters.avg,
                   "loss": loss,
                   "loss_avg": self.loss_meters.avg,
                   "lr": optimizer.param_groups[0]['lr'],
                   "|gn|": grad_norm}
        return payload
