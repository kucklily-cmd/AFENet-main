from torch.utils.data import DataLoader
from afeseg.datasets.potsdam_dataset import *
from afeseg.models.AFENet import AFENet
from afeseg.datasets.potsdam_dataset import PotsdamDataset
from afeseg.losses import *
from catalyst.contrib.nn import Lookahead
from catalyst import utils

# training hparam
max_epoch = 50
ignore_index = len(CLASSES)
train_batch_size = 8
val_batch_size = 8
lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
backbone_weight_decay = 0.01
num_classes = len(CLASSES)
classes = CLASSES

weights_name = "AFENet-res18-e{}".format(max_epoch)
weights_path = "model_weights/potsdam/{}".format(weights_name)
test_weights_name = "last-v1".format(max_epoch)
log_name = 'potsdam/{}'.format(weights_name)

monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None # the path for the pretrained model weight
gpus = 'auto'
resume_ckpt_path = None  # whether continue training with the checkpoint, default None

#  define the network
use_hgb = False
hgb_k = 30
hgb_pool_size = 32
use_fg_graph = True
fg_graph_k = 12
fg_graph_pool_size = 24
use_fg_graph_highres = False
use_skip_graph = True
use_skip_graph_highres = False
skip_graph_k = 12
skip_graph_pool_size = 32
use_boundary_head = True
net = AFENet(num_classes=num_classes, use_hgb=use_hgb, hgb_k=hgb_k, hgb_pool_size=hgb_pool_size,
             use_fg_graph=use_fg_graph, fg_graph_k=fg_graph_k, fg_graph_pool_size=fg_graph_pool_size,
             use_fg_graph_highres=use_fg_graph_highres, use_skip_graph=use_skip_graph,
             use_skip_graph_highres=use_skip_graph_highres, skip_graph_k=skip_graph_k,
             skip_graph_pool_size=skip_graph_pool_size, use_boundary_head=use_boundary_head)

# define the loss
loss = JointLoss(SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
                 DiceLoss(smooth=0.05, ignore_index=ignore_index), 1.0, 1.0)
use_aux_loss = False
use_boundary_loss = True
boundary_loss_weight = 0.15
boundary_width = 3

train_dataset = PotsdamDataset(data_root='data/potsdam/trainval', mode='train',
                               mosaic_ratio=0.25, transform=train_aug)

val_dataset = PotsdamDataset(data_root='data/potsdam/test', transform=val_aug)
test_dataset = PotsdamDataset(data_root='data/potsdam/test',
                              transform=val_aug)

train_loader = DataLoader(dataset=train_dataset,
                          batch_size=train_batch_size,
                          num_workers=8,
                          pin_memory=True,
                          shuffle=True,
                          drop_last=True)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=8,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False)

# define the optimizer
layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
net_params = utils.process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)

