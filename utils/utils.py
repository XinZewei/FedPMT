import os
import cv2
import json
import torch
import random
import numpy as np
from tqdm import tqdm
import torch.utils.data as data

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_sub_set(nums):
    sub_sets = [[]]
    for x in nums:
        sub_sets.extend([item + [x] for item in sub_sets])
    return sub_sets 

class DatasetSplit(data.Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        t = self.dataset[self.idxs[item]]
        return t
    
def loss_avg(losses, is_tensor, tasks):
    task = tasks.copy()
    task.append('total')
    out = {t : 0 for t in task}
    cou = {t: 1e-8 for t in task}
    if is_tensor:
        for loss in losses:
            for t in loss.keys():
                out[t] += loss[t].detach().cpu().numpy()
                if abs(loss[t].detach().cpu().numpy()) > 1e-6:
                    cou[t] += 1
    else:
        for loss in losses:
            for t in loss.keys():
                out[t] += loss[t]
                if abs(loss[t]) > 1e-6:
                    cou[t] += 1
    return {t : out[t] / cou[t] for t in task}