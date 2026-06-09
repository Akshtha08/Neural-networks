
from __future__ import print_function

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import numpy as np
import copy
import math
import torchvision
import torchvision.transforms as transforms

import os
import argparse
import csv
import time

from models import *
from utils import progress_bar
from model_pruning import our_pruned_model
# from model_pruning import prune_one_layer
# from model_pruning import our_pruned_model_ae_cbmi
from model_pruning import our_pruned_model_ae
from ptflops import get_model_complexity_info
from randomaug import RandAugment
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
from torch.utils.data import TensorDataset
from scipy.io import savemat


# parsers
parser = argparse.ArgumentParser(description='PyTorch CIFAR10/100 Training')
parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')  # resnets.. 1e-3, Vit..1e-4
parser.add_argument('--opt', default="adam")
parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
parser.add_argument('--noaug', action='store_false', help='disable use randomaug')
parser.add_argument('--noamp', action='store_true', help='disable mixed precision training. for older pytorch versions')
parser.add_argument('--nowandb', action='store_true', help='disable wandb')
parser.add_argument('--mixup', action='store_true', help='add mixup augumentations')
parser.add_argument('--net', default='vgg')
parser.add_argument('--dp', action='store_true', help='use data parallel')
parser.add_argument('--bs', default='128')
parser.add_argument('--size', default="32")
parser.add_argument('--n_epochs', type=int, default='1')
parser.add_argument('--patch', default='4', type=int, help="patch for ViT")
parser.add_argument('--dimhead', default="512", type=int)
parser.add_argument('--convkernel', default='8', type=int, help="parameter for convmixer")
parser.add_argument('--dataset', default='cifar10', type=str, help='dataset to use (cifar10 or cifar100)')

# args = parser.parse_args()
args, unknown = parser.parse_known_args()
# take in args
usewandb = args.nowandb
if usewandb:
    import wandb

    watermark = "{}_lr{}_{}".format(args.net, args.lr, args.dataset)
    wandb.init(project="cifar-challenge",
               name=watermark)
    wandb.config.update(args)

bs = int(args.bs)
imsize = int(args.size)

use_amp = not args.noamp
aug = args.noaug

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("the device is gpu:"+ device)
best_acc = 0  # best test accuracy
start_epoch = 0  # start from epoch 0 or last checkpoint epoch

# Data
# print('==> Preparing data..')
if args.net == "vit_timm":
    size = 384
else:
    size = imsize

# Set up normalization based on the dataset
if args.dataset == 'cifar10':
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    num_classes = 10
    dataset_class = torchvision.datasets.CIFAR10
elif args.dataset == 'cifar100':
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)
    num_classes = 100
    dataset_class = torchvision.datasets.CIFAR100
else:
    raise ValueError("Dataset must be either 'cifar10' or 'cifar100'")

# Set up class names based on the dataset
if args.dataset == 'cifar10':
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
else:
    # CIFAR100 has 100 classes, so we don't list them all here
    classes = None

# Model factory..
# print('==> Building model..')
# net = VGG('VGG19')
if args.net == 'res18':
    net = ResNet18(num_classes=num_classes)
elif args.net == 'vgg':
    net = VGG()
    # net = VGG('VGG16')
    # net = VGG('VGG19', num_classes=num_classes)
elif args.net == 'res34':
    net = ResNet34(num_classes=num_classes)
elif args.net == 'res50':
    net = ResNet50(num_classes=num_classes)
elif args.net == 'res101':
    net = ResNet101(num_classes=num_classes)
elif args.net == "convmixer":
    # from paper, accuracy >96%. you can tune the depth and dim to scale accuracy and speed.
    net = ConvMixer(256, 16, kernel_size=args.convkernel, patch_size=1, n_classes=num_classes)
elif args.net == "mlpmixer":
    from models.mlpmixer import MLPMixer

    net = MLPMixer(
        image_size=32,
        channels=3,
        patch_size=args.patch,
        dim=512,
        depth=6,
        num_classes=num_classes
    )
elif args.net == "vit_small":
    from models.vit_small import ViT

    net = ViT(
        image_size=size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=int(args.dimhead),
        depth=6,
        heads=8,
        mlp_dim=512,
        dropout=0.1,
        emb_dropout=0.1
    )
elif args.net == "vit_tiny":
    from models.vit_small import ViT

    net = ViT(
        image_size=size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=int(args.dimhead),
        depth=4,
        heads=6,
        mlp_dim=256,
        dropout=0.1,
        emb_dropout=0.1
    )
elif args.net == "simplevit":
    from models.simplevit import SimpleViT

    net = SimpleViT(
        image_size=size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=int(args.dimhead),
        depth=6,
        heads=8,
        mlp_dim=512
    )
elif args.net == "vit":
    # ViT for cifar10/100
    net = ViT(
        image_size=size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=int(args.dimhead),
        depth=6,
        heads=8,
        mlp_dim=512,
        dropout=0.1,
        emb_dropout=0.1
    )
elif args.net == "dyt":
    # DyT for cifar10/100
    net = DyT(
        image_size=size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=int(args.dimhead),
        depth=6,
        heads=8,
        mlp_dim=512,
        dropout=0.1,
        emb_dropout=0.1
    )
elif args.net == "vit_timm":
    import timm

    net = timm.create_model("vit_base_patch16_384", pretrained=True)
    net.head = nn.Linear(net.head.in_features, num_classes)
elif args.net == "cait":
    from models.cait import CaiT

    net = CaiT(
        image_size=size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=int(args.dimhead),
        depth=6,  # depth of transformer for patch to patch attention only
        cls_depth=2,  # depth of cross attention of CLS tokens to patch
        heads=8,
        mlp_dim=512,
        dropout=0.1,
        emb_dropout=0.1,
        layer_dropout=0.05
    )
elif args.net == "cait_small":
    from models.cait import CaiT

    net = CaiT(
        image_size=size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=int(args.dimhead),
        depth=6,  # depth of transformer for patch to patch attention only
        cls_depth=2,  # depth of cross attention of CLS tokens to patch
        heads=6,
        mlp_dim=256,
        dropout=0.1,
        emb_dropout=0.1,
        layer_dropout=0.05
    )
elif args.net == "swin":
    from models.swin import swin_t

    net = swin_t(window_size=args.patch,
                 num_classes=num_classes,
                 downscaling_factors=(2, 2, 2, 1))
elif args.net == "mobilevit":
    net = mobilevit_xxs(size, num_classes)
else:
    raise ValueError(f"'{args.net}' is not a valid model")

# For Multi-GPU
if 'cuda' in device:
    # print(device)
    if args.dp:
        print("using data parallel")
        net = torch.nn.DataParallel(net)  # make parallel
        cudnn.benchmark = True

if args.resume:
    # Load checkpoint.
    print('==> Resuming from checkpoint..')
    assert os.path.isdir('checkpoint'), 'Error: no checkpoint directory found!'
    checkpoint_path = './checkpoint/{}-{}-{}-ckpt.t7'.format(args.net, args.dataset, args.patch)
    checkpoint = torch.load(checkpoint_path)
    net.load_state_dict(checkpoint['net'])
    best_acc = checkpoint['acc']
    start_epoch = checkpoint['epoch']

# Loss is CE
criterion = nn.CrossEntropyLoss()

if args.opt == "adam":
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
elif args.opt == "sgd":
    optimizer = optim.SGD(net.parameters(), lr=args.lr)

# use cosine scheduling
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.n_epochs)

##### Training
# scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

def layer_memory_mb(model, dtype_bytes=4):
    for name, param in model.named_parameters():
        if 'conv' in name and 'weight' in name:
            mem = (param.numel() * dtype_bytes) / (1024 * 1024)
            print(f"{name:40s}: {mem:.4f} MB")  # ← prints here
def calculate_memory_mb(num_params, dtype_bytes=4):
    return (num_params * dtype_bytes) / (1024 * 1024)

def calculate_accuracy(model, loader, device):
    model.to(device)
    model.eval()
    top1_correct = 0
    top5_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            # Top-1 predictions
            # _, top1_preds = torch.max(outputs, dim=1)
            # top1_correct += (top1_preds == labels).sum().item()
            _, top1_preds = outputs.max(1)
            top1_correct += top1_preds.eq(labels).sum().item()

            # Top-5 predictions
            _, top5_preds = outputs.topk(5, dim=1)
            top5_correct += sum([1 if labels[i] in top5_preds[i] else 0 for i in range(len(labels))])

            total += labels.size(0)

    top1_acc = 100 * top1_correct / total
    top5_acc = 100 * top5_correct / total
    return top1_acc, top5_acc

def compress_model(net, decimal_places=4):
    for name, module in net.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        w = module.weight.data
        # Stage 1: Quantization
        quantized = w.round(decimals=decimal_places)
        # Stage 2: Unique Memory (sorted ascending)
        unique_vals = quantized.unique(sorted=True)
        N = len(unique_vals)
        n_bits = max(1, math.ceil(math.log2(N)))
        # Code List
        val_to_code = {}
        for i, val in enumerate(unique_vals):
            val_to_code[val.item()] = format(i, f'0{n_bits}b')
        # Stage 3: Code Memory
        code_memory = [val_to_code[val.item()] for val in quantized.flatten()]

        # Store connections ON the module so you can access them later
        module.unique_vals = unique_vals
        module.code_memory = code_memory
        module.original_shape = w.shape
        module.n_bits = n_bits
        
        with torch.no_grad():
            module.weight.data.copy_(quantized)

def calculate_conv_memory_mb(net, dtype_bytes=4):
    total_params = 0

    for module in net.modules():
        if isinstance(module, nn.Conv2d):
            total_params += module.weight.numel()

    return (total_params * dtype_bytes) / (1024 ** 2)

# def compress_model(net, decimal_places=4):
#     for name, module in net.named_modules():
#         if not isinstance(module, nn.Conv2d):
#             continue
#         w = module.weight.data
#
#         # Stage 1: Quantization
#         quantized = w.round(decimals=decimal_places)
#
#         # Stage 2 - Step 1: Unique-Memory (sorted)
#         unique_vals = quantized.unique(sorted=True)
#         N = len(unique_vals)
#
#         # Stage 2 - Step 2: n bits = log(N) / log(2)
#         n_bits = max(1, math.ceil(math.log2(N)))
#
#         # Stage 2 - Step 3: Code-List (each unique value gets a binary code)
#         # e.g. {-0.0035: '00', -0.0027: '01', 0.0044: '10', 0.0045: '11'}
#         code_list = {val.item(): format(i, f'0{n_bits}b')
#                      for i, val in enumerate(unique_vals)}
#
#         # Stage 3: Code-Assignment
#         # Replace every weight with its binary code → Code-Memory
#         flat = quantized.flatten()
#         code_memory = [code_list[v.item()] for v in flat]
#         # e.g. ['11','10','10','10','00','01','11','01','10']
#
#         # Store everything on module for memory calculation later
#         module.unique_vals = unique_vals   # Unique-Memory
#         module.code_list   = code_list     # Code-List
#         module.code_memory = code_memory   # Code-Memory (binary strings)
#         module.n_bits      = n_bits
#         module.original_shape = w.shape
#
#         # For accuracy: decode Code-Memory back to floats using Code-List + Unique-Memory
#         # binary string → index → unique_val
#         indices = torch.tensor([int(b, 2) for b in code_memory], dtype=torch.long)
#         reconstructed = unique_vals[indices].reshape(w.shape)
#
#         with torch.no_grad():
#             module.weight.data.copy_(reconstructed)







# def compress_model(net, decimal_places=4):
#     compressed = {}
#     for name, module in net.named_modules():
#         if not isinstance(module, nn.Conv2d):
#             continue
#         w = module.weight.data
#         # Stage 1: Quantization
#         quantized = w.round(decimals=decimal_places)
#         # Stage 2: Unique Memory (sorted ascending)
#         unique_vals = quantized.unique(sorted=True)
#         N = len(unique_vals)
#         n_bits = max(1, math.ceil(math.log2(N)))
#         # Code List
#         val_to_code = {}
#         for i, val in enumerate(unique_vals):
#             val_to_code[val.item()] = format(i, f'0{n_bits}b')
#         # Stage 3: Code Memory
#         code_memory = [val_to_code[val.item()] for val in quantized.flatten()]
#         compressed[name] = {'unique_memory': unique_vals,  # codebook
#                             'code_memory': code_memory,  # binary codes for every weight
#                             'n_bits': n_bits,
#                             'shape': tuple(w.shape)}  # to reconstruct later
#     return compressed

def calculate_bit_memory_mb(net, include_codebook=True):
    total_bits = 0
    total_codebook_bytes = 0
    for name, module in net.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        if not hasattr(module, 'code_memory'):
            continue
        # Code-Memory: each weight stored as n_bits instead of 32 bits
        num_weights = module.weight.data.numel()
        total_bits += num_weights * module.n_bits
        # Unique-Memory: N values stored as float32
        if include_codebook:
            total_codebook_bytes += len(module.unique_vals) * 4
    total_bytes = (total_bits / 8) + total_codebook_bytes
    return total_bytes / (1024 ** 2)

if usewandb:
    wandb.watch(net)

if __name__ == '__main__':
    # Data Set generation and loading
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.Resize(size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Add RandAugment with N, M(hyperparameter)
    if aug:
        N = 2;
        M = 14;
        transform_train.transforms.insert(0, RandAugment(N, M))

    # Prepare dataset
    trainset = dataset_class(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=bs, shuffle=True, num_workers=8)

    testset = dataset_class(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=8)
    prune_per = torch.tensor([0.25] * 5 + [0.65] * 8)
    # 1. Build model (NO cuda yet)
    net = VGG()
    original_ckpt = torch.load(
        'cifar10_vgg_16_bn_93_96.pt',
        map_location=device
    )
    net.load_state_dict(original_ckpt['state_dict'])
    net.eval()
    orig_top1, orig_top5 = calculate_accuracy(net, testloader, device)
    orig_mem = sum(p.numel() for p in net.parameters()) * 4 / (1024 ** 2)

    print(f"Original Model Memory : {orig_mem:.2f} MB")
    print(f"Original Top1 Acc     : {orig_top1:.2f}%")
    # 2. Apply EXACT SAME pruning used during training
    our_pruned_model_ae(net, prune_per)
    # 3. Move to device AFTER pruning
    net = net.to(device)
    # 4. Load checkpoint
    checkpoint = torch.load(
        'vgg-cifar10-ckpt_0-25-5+0_65-8_acc_94-29.t7',
        map_location=device
    )
    net.load_state_dict(checkpoint['net'])
    # 5. Eval mode
    net.eval()

    print(" Pruned model loaded successfully")
    print(f"Checkpoint accuracy (saved): {checkpoint.get('acc', 'N/A')}")


    compress_model(net, decimal_places=4)
    top1_after, top5_after = calculate_accuracy(net, testloader, device)
    print(f"Top-1 Accuracy: {top1_after:.2f}%")

    before_mb = calculate_conv_memory_mb(net)
    after_mb = calculate_bit_memory_mb(net, include_codebook=True)

    print(f"\nMemory BEFORE (FP32): {before_mb:.2f} MB")
    print(f"Memory AFTER  (bit-based): {after_mb:.2f} MB")


