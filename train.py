import argparse
import os
import random
from pathlib import Path
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch import nn
from tools.cfg import py2cfg
from tools.metric import Evaluator

os.environ['CUDNN_BENCHMARK'] = 'True'


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, help="Path to the config.", required=True)
    return parser.parse_args()


class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net

        self.loss = config.loss

        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)

    def forward(self, x):
        seg_pre = self.net(x)
        return seg_pre

    def training_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']

        prediction = self.net(img)
        prediction, boundary_prediction = self.unpack_prediction(prediction)
        loss = self.loss(prediction, mask)
        if self.use_boundary_loss(boundary_prediction):
            boundary_target, boundary_valid = self.make_boundary_target(
                mask,
                ignore_index=getattr(self.config, 'ignore_index', None),
                width=getattr(self.config, 'boundary_width', 3)
            )
            boundary_loss = self.boundary_loss(boundary_prediction, boundary_target, boundary_valid)
            loss = loss + self.config.boundary_loss_weight * boundary_loss
            self.log('train_boundary_loss', boundary_loss, prog_bar=False)

        # 添加MOH损失
        if hasattr(self.config, 'moh_loss_weight'):
            # 收集所有MOH模块的损失
            moh_losses = []
            for module in self.net.modules():
                if isinstance(module, MoHAttention) and module.load_balancing_loss is not None:
                    moh_losses.append(module.load_balancing_loss)
                    module.load_balancing_loss = None  # 重置损失

            if moh_losses:
                moh_loss = sum(moh_losses)
                loss = loss + self.config.moh_loss_weight * moh_loss

        pre_mask = nn.Softmax(dim=1)(prediction)

        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_train.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        return {"loss": loss}

    def on_train_epoch_end(self):
        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_train.F1()[:-1])
        else:
            mIoU = np.nanmean(self.metrics_train.Intersection_over_Union())
            F1 = np.nanmean(self.metrics_train.F1())

        OA = np.nanmean(self.metrics_train.OA())
        iou_per_class = self.metrics_train.Intersection_over_Union()
        eval_value = {'mIoU': mIoU,
                      'F1': F1,
                      'OA': OA}
        print('train:', eval_value)

        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou
        print(iou_value)
        self.metrics_train.reset()
        log_dict = {'train_mIoU': mIoU, 'train_F1': F1, 'train_OA': OA}
        self.log_dict(log_dict, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']
        prediction = self.forward(img)
        prediction, _ = self.unpack_prediction(prediction)
        pre_mask = nn.Softmax(dim=1)(prediction)
        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        loss_val = self.loss(prediction, mask)
        return {"loss_val": loss_val}

    @staticmethod
    def unpack_prediction(prediction):
        if isinstance(prediction, (tuple, list)):
            boundary_prediction = prediction[1] if len(prediction) > 1 else None
            return prediction[0], boundary_prediction
        return prediction, None

    def use_boundary_loss(self, boundary_prediction):
        return (
            boundary_prediction is not None and
            getattr(self.config, 'use_boundary_loss', False) and
            getattr(self.config, 'boundary_loss_weight', 0.0) > 0
        )

    @staticmethod
    def make_boundary_target(mask, ignore_index=None, width=3):
        valid = torch.ones_like(mask, dtype=torch.bool)
        if ignore_index is not None:
            valid = mask != ignore_index

        boundary = torch.zeros_like(mask, dtype=torch.bool)
        diff_h = mask[:, 1:, :] != mask[:, :-1, :]
        valid_h = valid[:, 1:, :] & valid[:, :-1, :]
        diff_h = diff_h & valid_h
        boundary[:, 1:, :] |= diff_h
        boundary[:, :-1, :] |= diff_h

        diff_w = mask[:, :, 1:] != mask[:, :, :-1]
        valid_w = valid[:, :, 1:] & valid[:, :, :-1]
        diff_w = diff_w & valid_w
        boundary[:, :, 1:] |= diff_w
        boundary[:, :, :-1] |= diff_w

        boundary = boundary.float().unsqueeze(1)
        valid = valid.float().unsqueeze(1)
        if width > 1:
            kernel_size = width if width % 2 == 1 else width + 1
            padding = kernel_size // 2
            boundary = F.max_pool2d(boundary, kernel_size=kernel_size, stride=1, padding=padding)
        return boundary, valid

    @staticmethod
    def boundary_loss(boundary_prediction, boundary_target, boundary_valid):
        if boundary_prediction.shape[-2:] != boundary_target.shape[-2:]:
            boundary_prediction = F.interpolate(
                boundary_prediction,
                size=boundary_target.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        boundary_target = boundary_target.to(device=boundary_prediction.device, dtype=boundary_prediction.dtype)
        boundary_valid = boundary_valid.to(device=boundary_prediction.device, dtype=boundary_prediction.dtype)

        pos = (boundary_target * boundary_valid).sum()
        neg = ((1.0 - boundary_target) * boundary_valid).sum()
        pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 20.0).detach().view(1)
        bce = F.binary_cross_entropy_with_logits(
            boundary_prediction,
            boundary_target,
            pos_weight=pos_weight,
            reduction='none'
        )
        bce = (bce * boundary_valid).sum() / boundary_valid.sum().clamp_min(1.0)

        prob = torch.sigmoid(boundary_prediction) * boundary_valid
        target = boundary_target * boundary_valid
        intersection = (prob * target).sum()
        dice = 1.0 - (2.0 * intersection + 1.0) / (prob.sum() + target.sum() + 1.0)
        return bce + dice

    def on_validation_epoch_end(self):
        if 'vaihingen' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        elif 'potsdam' in self.config.log_name:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
            F1 = np.nanmean(self.metrics_val.F1()[:-1])
        else:
            mIoU = np.nanmean(self.metrics_val.Intersection_over_Union())
            F1 = np.nanmean(self.metrics_val.F1())

        OA = np.nanmean(self.metrics_val.OA())
        iou_per_class = self.metrics_val.Intersection_over_Union()

        eval_value = {'mIoU': mIoU,
                      'F1': F1,
                      'OA': OA}
        print('val:', eval_value)
        iou_value = {}
        for class_name, iou in zip(self.config.classes, iou_per_class):
            iou_value[class_name] = iou
        print(iou_value)

        self.metrics_val.reset()
        log_dict = {'val_mIoU': mIoU, 'val_F1': F1, 'val_OA': OA}
        self.log_dict(log_dict, prog_bar=True)

    def configure_optimizers(self):
        optimizer = self.config.optimizer
        lr_scheduler = self.config.lr_scheduler

        return [optimizer], [lr_scheduler]

    def train_dataloader(self):

        return self.config.train_loader

    def val_dataloader(self):

        return self.config.val_loader


# training
def main():
    args = get_args()
    config = py2cfg(args.config_path)
    seed_everything(42)

    checkpoint_callback = ModelCheckpoint(save_top_k=config.save_top_k, monitor=config.monitor,
                                          save_last=config.save_last, mode=config.monitor_mode,
                                          dirpath=config.weights_path,
                                          filename=config.weights_name)
    logger = CSVLogger('logs', name=config.log_name)

    model = Supervision_Train(config)
    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)

    trainer = pl.Trainer(devices=config.gpus, max_epochs=config.max_epoch, accelerator='auto',
                         check_val_every_n_epoch=config.check_val_every_n_epoch,
                         callbacks=[checkpoint_callback], strategy='auto',
                         logger=logger)
    trainer.fit(model=model, ckpt_path=config.resume_ckpt_path)


if __name__ == "__main__":
    main()
