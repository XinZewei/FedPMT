import torch
import torch.nn as nn
import torch.nn.functional as F
from model.hrnet import hrnetv2p_w18_s
from model.swin import swin_t
from model.resnet import resnet18
from model.aspp import DeepLabHead


class Net(nn.Module):
    def __init__(self, args, tasks=None):
        super(Net, self).__init__()
        self.args = args
        if tasks == None:
            self.tasks = args.TASKS
        else:
            self.tasks = tasks

        if args.model == 'swin-t':
            self.backbone = swin_t(pretrained=True)
            self.head = torch.nn.ModuleDict({task: DeepLabHead(768, args.TASK_NUM_OUTPUT[task], args.SCALE) for task in self.tasks})
        elif args.model == 'hrnet-18':
            self.backbone = hrnetv2p_w18_s(pretrained=True)
            self.head = torch.nn.ModuleDict({task: DeepLabHead(144, args.TASK_NUM_OUTPUT[task], args.SCALE) for task in self.tasks})

    def forward(self, x, tasks = None):
        if tasks is None:
            tasks = self.tasks

        x = self.backbone(x)[-1]
        out = {t: F.interpolate(self.head[t](x), self.args.SCALE, mode='bilinear') for t in tasks}

        return out


class SingleNet(nn.Module):
    def __init__(self, args, task):
        super(SingleNet, self).__init__()
        self.args = args
        self.task = task

        if args.model == 'swin-t':
            self.backbone = swin_t(pretrained=True)
            self.head = DeepLabHead(768, args.TASK_NUM_OUTPUT[task], args.SCALE)
        elif args.model == 'hrnet-18':
            self.backbone = hrnetv2p_w18_s(pretrained=True)
            self.head = DeepLabHead(144, args.TASK_NUM_OUTPUT[task], args.SCALE)
            
    def forward(self, x, tasks = None):
        x = self.backbone(x)[-1]
        out = F.interpolate(self.head(x), self.args.SCALE, mode='bilinear')
        return out

