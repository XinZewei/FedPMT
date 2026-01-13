import torch
from torch import nn
from model.net import Net

class ReParam:
    def __init__(self, args, tasks, w):
        self.net = Net(args, tasks).cuda()
        self.w_modules_names = []

        for name, module in self.net.named_modules():
            for n, p in module.named_parameters(recurse=False):
                self.w_modules_names.append([name, n, module])

        for name, n, module in self.w_modules_names:
            delattr(module, n)
            module.register_buffer(n, None)

        for name, n, module in self.w_modules_names:
            setattr(module, n, w[name + '.' + n])

    def forward_with_param(self, x):
        return self.net(x)