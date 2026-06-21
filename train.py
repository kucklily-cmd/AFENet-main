import argparse
import json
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
from torch.utils.data import DataLoader
from tools.cfg import py2cfg
from tools.kfold import make_kfold_split, save_split_manifest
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
    arg("--seed", type=int, default=42, help="Global random seed.")
    arg("--kfold", type=int, default=None, help="Enable k-fold validation with the given number of folds.")
    arg("--fold", type=int, default=None, help="Zero-based fold index to use as validation.")
    arg("--kfold-seed", type=int, default=None, help="Seed used only for assigning samples to folds.")
    arg("--kfold-unit", choices=["image", "patch"], default="image",
        help="Split by source image groups or by individual patches.")
    arg("--kfold-strategy", choices=["balanced", "random"], default="balanced",
        help="Balanced uses mask class histograms to make folds more comparable.")
    arg("--class-balance-weights", type=str, default=None,
        help="Comma-separated class weights for balanced k-fold, e.g. '4:3,5:3' for Car and Clutter.")
    arg("--min-val-groups", type=int, default=1,
        help="Minimum number of source-image groups in each validation fold.")
    arg("--spatial-balance-weight", type=float, default=0.0,
        help="Penalty weight for balancing source-image row/column positions across folds.")
    arg("--kfold-data-root", type=str, default=None,
        help="Override the config train dataset root used as the k-fold pool.")
    arg("--split-manifest-dir", type=Path, default=Path("splits/kfold"),
        help="Directory where k-fold split manifests are written.")
    arg("--split-manifest", type=Path, default=None,
        help="Reuse a saved split manifest JSON instead of generating a new k-fold split.")
    arg("--dry-run-split", action="store_true", help="Create and print the split, then exit before training.")
    return parser.parse_args()


def clone_dataset(dataset, img_ids=None, mode=None, transform=None, mosaic_ratio=None, data_root=None):
    return dataset.__class__(
        data_root=data_root if data_root is not None else dataset.data_root,
        mode=mode if mode is not None else dataset.mode,
        img_dir=dataset.img_dir,
        mask_dir=dataset.mask_dir,
        img_suffix=dataset.img_suffix,
        mask_suffix=dataset.mask_suffix,
        transform=transform if transform is not None else dataset.transform,
        mosaic_ratio=mosaic_ratio if mosaic_ratio is not None else dataset.mosaic_ratio,
        img_size=dataset.img_size,
        img_ids=img_ids,
    )


def clone_loader(loader, dataset, batch_size, shuffle, drop_last):
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=getattr(loader, "num_workers", 0),
        pin_memory=getattr(loader, "pin_memory", False),
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=getattr(loader, "collate_fn", None),
    )


def validate_loaders(config):
    train_size = len(config.train_dataset)
    val_size = len(config.val_dataset)
    train_batches = len(config.train_loader)
    val_batches = len(config.val_loader)
    print(
        "data loaders:",
        {
            "train_samples": train_size,
            "val_samples": val_size,
            "train_batches": train_batches,
            "val_batches": val_batches,
        },
    )
    if train_size == 0 or train_batches == 0:
        raise ValueError("Training dataset/dataloader is empty.")
    if val_size == 0 or val_batches == 0:
        raise ValueError("Validation dataset/dataloader is empty, so val metrics cannot be logged.")


def apply_split_to_config(config, split, data_root=None):
    source_dataset = config.train_dataset
    data_root = data_root if data_root else source_dataset.data_root
    pool_dataset = clone_dataset(source_dataset, data_root=data_root)
    val_template = getattr(config, "val_dataset", source_dataset)

    train_dataset = clone_dataset(
        pool_dataset,
        img_ids=split["train_ids"],
        mode="train",
        transform=source_dataset.transform,
        mosaic_ratio=source_dataset.mosaic_ratio,
        data_root=data_root,
    )
    val_dataset = clone_dataset(
        pool_dataset,
        img_ids=split["val_ids"],
        mode="val",
        transform=val_template.transform,
        mosaic_ratio=0.0,
        data_root=data_root,
    )

    config.train_dataset = train_dataset
    config.val_dataset = val_dataset
    config.train_loader = clone_loader(
        config.train_loader,
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        drop_last=True,
    )
    config.val_loader = clone_loader(
        config.val_loader,
        val_dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        drop_last=False,
    )
    return data_root


def apply_kfold_split(config, args):
    if args.split_manifest is not None:
        with args.split_manifest.open("r", encoding="utf-8") as f:
            split = json.load(f)

        data_root = args.kfold_data_root if args.kfold_data_root else split.get("data_root")
        data_root = apply_split_to_config(config, split, data_root=data_root)

        split_name = args.split_manifest.stem
        base_log_name = str(config.log_name)
        config.log_name = f"{base_log_name}/fixed_split/{split_name}"
        config.weights_path = os.path.join(str(config.weights_path), "fixed_split", split_name)
        config.weights_name = f"{config.weights_name}-{split_name}"
        print(
            "fixed split:",
            {
                "manifest": str(args.split_manifest),
                "data_root": data_root,
                "train_patches": len(split["train_ids"]),
                "val_patches": len(split["val_ids"]),
                "train_groups": len(split.get("train_groups", [])),
                "val_groups": len(split.get("val_groups", [])),
            },
        )
        return split

    if args.kfold is None and args.fold is None:
        return None
    if args.kfold is None or args.fold is None:
        raise ValueError("--kfold and --fold must be provided together.")

    split_seed = args.kfold_seed if args.kfold_seed is not None else args.seed
    source_dataset = config.train_dataset
    data_root = args.kfold_data_root if args.kfold_data_root else source_dataset.data_root
    pool_dataset = clone_dataset(source_dataset, data_root=data_root)

    split = make_kfold_split(
        img_ids=pool_dataset.img_ids,
        num_folds=args.kfold,
        fold_index=args.fold,
        seed=split_seed,
        split_unit=args.kfold_unit,
        strategy=args.kfold_strategy,
        dataset=pool_dataset,
        num_classes=config.num_classes,
        class_balance_weights=args.class_balance_weights,
        min_val_groups=args.min_val_groups,
        spatial_balance_weight=args.spatial_balance_weight,
    )

    apply_split_to_config(config, split, data_root=data_root)

    base_log_name = str(config.log_name)
    suffix = f"kfold{args.kfold}_{args.kfold_strategy}_{args.kfold_unit}_seed{split_seed}/fold{args.fold}"
    config.log_name = f"{base_log_name}/{suffix}"
    config.weights_path = os.path.join(str(config.weights_path), suffix)
    config.weights_name = f"{config.weights_name}-fold{args.fold}"

    safe_log_name = base_log_name.replace("\\", "__").replace("/", "__")
    manifest_path = args.split_manifest_dir / safe_log_name / (
        f"k{args.kfold}_{args.kfold_strategy}_{args.kfold_unit}_seed{split_seed}_fold{args.fold}.json"
    )
    save_split_manifest(
        manifest_path,
        split,
        extra={
            "data_root": data_root,
            "img_dir": pool_dataset.img_dir,
            "mask_dir": pool_dataset.mask_dir,
            "img_suffix": pool_dataset.img_suffix,
            "mask_suffix": pool_dataset.mask_suffix,
            "log_name": config.log_name,
            "weights_path": config.weights_path,
        },
    )

    print(
        "k-fold split:",
        {
            "fold": args.fold,
            "k": args.kfold,
            "strategy": args.kfold_strategy,
            "unit": args.kfold_unit,
            "class_balance_weights": args.class_balance_weights,
            "min_val_groups": args.min_val_groups,
            "spatial_balance_weight": args.spatial_balance_weight,
            "train_patches": len(split["train_ids"]),
            "val_patches": len(split["val_ids"]),
            "train_groups": len(split["train_groups"]),
            "val_groups": len(split["val_groups"]),
            "manifest": str(manifest_path),
        },
    )
    return split


class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net

        self.loss = config.loss

        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)
        self.val_batch_count = 0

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
        self.val_batch_count += 1
        prediction = self.forward(img)
        prediction, _ = self.unpack_prediction(prediction)
        pre_mask = nn.Softmax(dim=1)(prediction)
        pre_mask = pre_mask.argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())

        loss_val = self.loss(prediction, mask)
        self.log('val_loss', loss_val, prog_bar=False, on_step=False, on_epoch=True)
        return {"loss_val": loss_val}

    def on_validation_epoch_start(self):
        self.val_batch_count = 0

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
        if self.val_batch_count == 0:
            raise RuntimeError("Validation epoch finished without any batches; val metrics cannot be computed.")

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
        self.val_batch_count = 0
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
    seed_everything(args.seed)
    apply_kfold_split(config, args)
    validate_loaders(config)
    if args.dry_run_split:
        return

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
