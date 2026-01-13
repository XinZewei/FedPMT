import os
import copy
import math
import torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from model.net import Net
from model.net import SingleNet
from model.reparam import ReParam
from torch.utils.data import DataLoader
from utils.save import save_predictions
from utils.utils import DatasetSplit, loss_avg
from utils.utils_get import get_criterion, get_cuda_data
from evaluation.evaluate_utils import PerformanceMeter, get_output

class FedPMT(object):
    def __init__(self, args, train_data, test_data, dict_users, mask):
        self.args = args
        self.mask = mask
        self.method = 'FedPMT'
        self.train_data, self.test_data, self.dict_users = train_data, test_data, dict_users
        self.glob_net = [SingleNet(args, args.TASKS[i]).cuda() for i in range(args.task_num)]
        self.refer_grad = [SingleNet(args, args.TASKS[i]).cuda().state_dict() for i in range(args.task_num)]
        self.beta = self.initial_beta()
        
    def initial_beta(self):
        n = pow(2, self.args.task_num)
        beta = torch.zeros(n, self.args.task_num, self.args.task_num)
        for i in range(1, n):
            for j in range(self.args.task_num):
                beta[i][j] = torch.tensor([i >>d & 1 for d in range(self.args.task_num)][::-1])
        beta = (-(2 * beta - 1) / n).cuda()
        return beta
    
    def initial_clients(self):
        self.clients = []
        for idx in range(self.args.num_users):
            self.clients.append(Client(self.args, idx, DatasetSplit(self.train_data, self.dict_users[idx]), self.mask[idx], self.args.beta_lr))
    
    def m2i(self, m):
        return int("".join(str(i) for i in m),2)
    
    def beta_pseudo_task_update(self, w, delta_w, t_id, mask, beta, epoch):
        w_new = copy.deepcopy(w)
        for k in w.keys():
            rk = self.get_refer_key(k)
            tmp = 0.
            for id_t, do_t in enumerate(mask):
                if 'head.4' not in rk:
                    tmp += self.get_pseudo_task_update(delta_w, beta, id_t, t_id, rk)
            w_new[k] = w_new[k] + tmp
        return w_new
    
    def get_pseudo_task_update(self, delta_w, beta, source_task, target_task, k, rk):
        return beta[target_task][source_task] *  torch.sum(delta_w[k] * self.refer_grad[source_task][rk]) / (torch.sum(self.refer_grad[source_task][rk] * self.refer_grad[source_task][rk]) + 1e-12) * self.refer_grad[source_task][rk]
    
    def aggregation(self, W, Delta_W, beta_ks, idxs_users, mask, epoch):
        self.beta_avg(beta_ks, idxs_users)
        task_num = np.sum(mask, axis=0)
        beta_w = self.adjustment_beta(W, Delta_W, mask, idxs_users, epoch)

        for id_t in range(self.args.task_num):
            if task_num[id_t] == 0:
                continue
            w_avg = self.glob_net[id_t].state_dict()
            for k in w_avg.keys():
                rk = self.get_refer_key(k)
                tmp = 0.
                for i, id_u in enumerate(idxs_users):
                    if mask[i][id_t] == 1:
                        tmp += beta_w[i][id_t][rk]
                tmp = torch.div(tmp, task_num[id_t])
                if self.args.refer_avg:
                    self.refer_grad[id_t][k] = torch.div(tmp - w_avg[k] + self.refer_grad[id_t][k], 2)
                else:
                    self.refer_grad[id_t][k] = tmp - w_avg[k]
                w_avg[k] = tmp
            self.glob_net[id_t].load_state_dict(w_avg)
    
    def generate_partial_multi_task_model(self, tasks):
        net = Net(self.args, tasks).cuda()
        w_avg_b = self.ZEROS(copy.deepcopy(net.backbone.state_dict()))
        glob_weight = [sig_net.backbone.state_dict() for sig_net in self.glob_net]
        for k in w_avg_b.keys():
            tmp, all = 0, 0
            for id_t, task in enumerate(self.args.TASKS):
                if task not in tasks:
                    continue
                tmp += glob_weight[id_t][k]
                all += 1
            w_avg_b[k] = torch.div(tmp, all)
        net.backbone.load_state_dict(w_avg_b)
        for id_t, task in enumerate(self.args.TASKS):
            if task in tasks:
                net.head[self.args.TASKS[id_t]].load_state_dict(self.glob_net[id_t].head.state_dict())
        return net
    
    def adjustment_beta(self, W, Delta_W, mask, idx_usr, epoch):
        STmodel = [[] for _ in range(len(W))]
        for i, w in enumerate(W):
            for t_id, m in enumerate(mask[i]):
                if m == 1:
                    STmodel[i].append(self.beta_pseudo_task_update(w, Delta_W[i], t_id, mask[i], self.beta[self.m2i(mask[i])], epoch))
                else:
                    STmodel[i].append(0)
        return STmodel
    
    def train_epoch(self, epoch, idxs_users):
        w_locals, delta_ws, loss_locals, beta_ks = [], [], [], {}
        with tqdm(total= len(idxs_users)) as _tqdm:
            _tqdm.set_description('epoch {}'.format(epoch))
            for i, idx in enumerate(idxs_users):
                net_k = self.generate_partial_multi_task_model(self.clients[idx].tasks)
                w, delta_w, beta_k, loss = self.clients[idx].local_train(net_k, self.beta[self.m2i(self.mask[idx])].clone().detach(), self.refer_grad, epoch)
                w_locals.append(copy.deepcopy(w))
                delta_ws.append(copy.deepcopy(delta_w))
                loss_locals.append(copy.deepcopy(loss))
                if self.m2i(self.mask[idx]) in beta_ks:
                    beta_ks[self.m2i(self.mask[idx])].append(beta_k)
                else:
                    beta_ks[self.m2i(self.mask[idx])] = [beta_k]
                _tqdm.set_postfix(loss={k : format(v, '.2f') for k, v in loss_avg(loss_locals, False, self.args.TASKS).items()})
                _tqdm.update(1)
        
        self.aggregation(w_locals, delta_ws, beta_ks, idxs_users, self.mask[idxs_users], epoch)
        return loss_avg(loss_locals, False, self.args.TASKS)
    
    def beta_avg(self, beta_ks):
        for k, v in beta_ks.items():
            self.beta[k] = torch.stack(v, dim=0).mean(dim=0)
        return
    
    @torch.no_grad()
    def test(self):
        tasks = self.args.TASKS
        performance_meter = PerformanceMeter(self.args.db_name, tasks)
        test_loader = DataLoader(self.test_data, batch_size=self.args.valBatch, shuffle=False, drop_last=False)

        net = Net(self.args).cuda()
        self.fedavg(net, [1 for _ in range(self.args.task_num)])

        net.eval()
        with tqdm(total= len(test_loader)) as _tqdm:
            for i, batch in enumerate(test_loader):
                _tqdm.set_description('eval')
                with torch.no_grad():
                    # batch, img_id, img_size = batch
                    images = batch['image'].cuda(non_blocking=True)
                    targets = {task: batch[task].cuda(non_blocking=True) for task in tasks}
                    output = net(images)

                    performance_meter.update({t: get_output(output[t], t) for t in tasks}, {t: targets[t] for t in tasks})
                _tqdm.update(1)

        eval_results = performance_meter.get_score(verbose = False)
        for k, v in eval_results.items():
            print("\t", k, v)
        print(self.beta)

        return eval_results
    
    def save_model(self, epoch, Tag):
        dirs = os.path.join(self.args.model_dir, str(epoch))
        if not os.path.exists(dirs):
            os.mkdir(dirs)
        for i, sig_net in enumerate(self.glob_net):
            torch.save(sig_net.state_dict(), os.path.join(dirs, '{}_{}_task-{}.pth'.format(Tag, epoch, self.args.TASKS[i])))
        return

    def get_refer_key(self, k):
        if k[:4] == 'head':
            rk = k.split('.')
            del rk[1]
            rk = '.'.join(rk)
        else:
            rk = k
        return rk
    
class Client():
    def __init__(self, args, idx, train_data, mask):
        self.client_id = idx
        self.args = args
        self.mask = mask
        self.train_data = train_data
        self.method = 'FedPMT'
        self.tasks = []
        for i, m in enumerate(mask):
            if m == 1:
                self.tasks.append(args.TASKS[i])

    def local_train(self, net, beta_localT, refer_grad, epoch):
        origin_w = copy.deepcopy(net.state_dict())
        ldr_train = DataLoader(self.train_data, batch_size = self.args.local_bs, shuffle = True)
        criterion = get_criterion(self.args, self.tasks).cuda()
        mylr = max(self.args.lr * pow((self.args.epochs - epoch + 1) / self.args.epochs, 0.9), self.args.min_lr)
        if self.args.optim == 'Adam':
            optimizer = torch.optim.Adam(net.parameters(), lr = mylr, weight_decay=1e-4)
        else:
            optimizer = torch.optim.SGD(net.parameters(), lr=mylr, momentum=self.args.momentum, weight_decay=5e-4)

        loss_all = []
        net.train()
        for epoch in range(self.args.local_ep):
            loss_epoch = []
            for i, cpu_batch in enumerate(ldr_train):
                images, batch = get_cuda_data(cpu_batch)
                # images, batch, img_id, img_size = get_cuda_data(cpu_batch)
                output = net(images)
                loss_dict = criterion(output, batch, self.tasks)
                optimizer.zero_grad()
                loss_dict['total'].backward()
                optimizer.step()
                loss_epoch.append(loss_dict)
            loss_all.append(loss_avg(loss_epoch, True, self.args.TASKS))
        delta_w = copy.deepcopy(net.state_dict())
        for k in delta_w.keys():
            delta_w[k] -= origin_w[k]
        beta = self.local_train_beta(net, delta_w, refer_grad, beta_localT, ldr_train, epoch)
        return net.state_dict(), delta_w, beta, loss_avg(loss_all, False, self.args.TASKS)
    
    def local_train_beta(self, net, delta_w, refer_grad, beta, ldr_train, epoch):
        beta = nn.Parameter(beta, requires_grad=True)
        opt_lr = max(self.args.beta_lr * (self.args.epochs - epoch + 1) / self.args.epochs, self.args.min_beta_lr)
        opt = torch.optim.Adam(nn.ParameterList([beta]), lr = opt_lr, weight_decay=1e-4)
        Nets, crits, t_ids = [], [], []

        for i, m in enumerate(self.mask):
            if m == 0:
                continue
            beta_w = self.get_beta_w(net, delta_w, refer_grad, beta, i)
            Nets.append(ReParam(self.args, self.tasks, beta_w))
            crits.append(get_criterion(self.args, [self.args.TASKS[i]]).cuda())
            t_ids.append(i)

        for batch_i, cpu_batch in enumerate(ldr_train):
            images, batch, img_id, img_size = get_cuda_data(cpu_batch)
            for i, t_id in enumerate(t_ids):
                output = Nets[i].forward_with_param(images)
                loss_dict = crits[i](output, batch, [self.args.TASKS[t_id]])
                Nets[i].net.zero_grad()
                opt.zero_grad()
                loss_dict['total'].backward(retain_graph=True)
                opt.step()
        return beta.clone().detach()

    def get_refer_key(self, k):
        if k[:4] == 'head':
            rk = k.split('.')
            del rk[1]
            rk = '.'.join(rk)
        else:
            rk = k
        return rk
    
    def get_beta_w(self, net, delta_w, refer_grad, beta, target_task):
        tmp_w = copy.deepcopy(net.state_dict())
        for k in delta_w.keys():
            rk = self.get_refer_key(k)
            tmp1 = 0.
            for id_t, do_t in enumerate(self.mask):
                if 'head.4' not in rk:
                    tmp1 += beta[target_task][id_t] * torch.sum(delta_w[k] * refer_grad[id_t][rk]) / (torch.sum(refer_grad[id_t][rk] * refer_grad[id_t][rk]) + 1e-12) * refer_grad[id_t][rk]
            tmp_w[k] = tmp_w[k] + tmp1
        return tmp_w