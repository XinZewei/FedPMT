import os
import torch
import torchvision
import numpy as np
from dataset import transforms as MYtransforms
from losses.loss import MultiTaskLoss
from torch.utils.data import DataLoader
from torchvision import transforms


def get_transformations(args):
    train_transforms = torchvision.transforms.Compose(
        [
            MYtransforms.RandomScaling(scale_factors=[0.5, 2.0], discrete=False),
            MYtransforms.RandomCrop(size=args.SCALE, cat_max_ratio=0.75),
            MYtransforms.RandomHorizontalFlip(p=0.5),
            MYtransforms.PhotoMetricDistortion(),
            MYtransforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            MYtransforms.PadImage(size=args.SCALE),
            MYtransforms.AddIgnoreRegions(),
            MYtransforms.ToTensor(),
        ]
    )

    valid_transforms = torchvision.transforms.Compose(
        [
            MYtransforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            MYtransforms.PadImage(size=args.SCALE),
            MYtransforms.AddIgnoreRegions(),
            MYtransforms.ToTensor(),
        ]
    )
    return train_transforms, valid_transforms

def get_train_dataloader(args, dataset):
    trainloader = DataLoader(dataset, batch_size=args.trBatch, shuffle=True, drop_last=True)
    return trainloader


def get_test_dataloader(args, dataset):
    testloader = DataLoader(dataset, batch_size=args.valBatch, shuffle=False, drop_last=False)
    return testloader

def get_data(args):

    if args.db_name == 'NYUDv2':
        from dataset.NYUDv2 import NYUD_MT
        train_transforms, val_transforms = get_transformations(args)
        train_dataset = NYUD_MT(os.path.join(args.data_dir, args.db_name), transform=train_transforms, split='train')
        test_dataset = NYUD_MT(os.path.join(args.data_dir, args.db_name), transform=val_transforms, split='val')
    elif args.db_name == 'PASCALContext':
        from dataset.PASCAL_CONTEXT import PASCALContext
        train_transforms, val_transforms = get_transformations(args)
        train_dataset = PASCALContext(os.path.join(args.data_dir, args.db_name), transform=train_transforms, split='train')
        test_dataset = PASCALContext(os.path.join(args.data_dir, args.db_name), transform=val_transforms, split='val')

    num_items = int(len(train_dataset) / args.num_users)
    dict_users, all_idxs = {}, [i for i in range(len(train_dataset))]
    for i in range(args.num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return train_dataset, test_dataset, dict_users

def to_cuda(batch):
    if type(batch) == dict:
        out = {}
        for k, v in batch.items():
            if k == "meta":
                out[k] = v
            else:
                out[k] = to_cuda(v)
        return out
    elif type(batch) == torch.Tensor:
        return batch.cuda(non_blocking=True)
    elif type(batch) == list:
        return [to_cuda(v) for v in batch]
    else:
        return batch

def get_cuda_data(cpu_batch):
    batch = cpu_batch
    # batch, img_id, img_size = cpu_batch
    batch = to_cuda(batch)
    images = batch['image']
    return images, batch
    # return images, batch, img_id, img_size

def get_cpu_data(cpu_batch):
    batch, img_id, img_size = cpu_batch
    # batch = to_cuda(batch)
    images = batch['image']
    return images, batch, img_id, img_size


def get_loss(args, task=None):
    """ Return loss function for a specific task """

    if task == 'edge':
        from losses.loss_function import BalancedBinaryCrossEntropyLoss
        criterion = BalancedBinaryCrossEntropyLoss(pos_weight=0.95, ignore_index=255)

    elif task == 'semseg' or task == 'human_parts':
        from losses.loss_function import CrossEntropyLoss
        criterion = CrossEntropyLoss(ignore_index=255)

    elif task == 'normals':
        from losses.loss_function import L1Loss
        criterion = L1Loss(normalize=True, ignore_index=255)

    elif task == 'sal':
        from losses.loss_function import CrossEntropyLoss
        criterion = CrossEntropyLoss(balanced=True, ignore_index=255) 

    elif task == 'depth':
        from losses.loss_function import L1Loss
        criterion = L1Loss()

    else:
        criterion = None

    return criterion

def get_criterion(args, tasks):
    loss_ft = torch.nn.ModuleDict({task: get_loss(args, task) for task in tasks})
    loss_weights = {'semseg': 2.0, 'depth': 1.0, 'normals': 10.0, "human_parts" : 2.0, "sal" : 5.0, 'edge': 50.0}
    return MultiTaskLoss(args, tasks, loss_ft, loss_weights)

def get_optimizer(model):
    
    params = model.parameters()
    optimizer = torch.optim.Adam(params, lr = 0.00004, weight_decay=1e-4)
    from utils.utils import PolynomialLR
    scheduler = PolynomialLR(optimizer, 40000, gamma=0.9, min_lr=0.)
    return scheduler, optimizer



def get_mask(args, min_tasks, total_tasks):
    mask = np.random.randint(0, 2, args.num_users * total_tasks).reshape(args.num_users, total_tasks)
    for i in range(args.num_users):
        while np.sum(mask[i]) < min_tasks:
            mask[i] = np.random.randint(0, 2, total_tasks)
    task_num = np.sum(mask, axis=0)

    with open(os.path.join(args.result_dir, "clients_task.txt"), 'w') as f:
        f.write('{}\n'.format(task_num))
        for i in range(args.num_users):
            f.write(str(mask[i]) + '\n')
    return mask, task_num