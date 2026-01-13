import os
import json
import torch
import numpy as np
from utils.utils import set_seed
from utils.utils_get import get_data, get_mask
from utils.pargs import NYUD_pargs, PASCAL_pargs
from utils.plt import plt_loss, plt_eval, prt_delta_m

from fmtl.FedPMT import FedPMT

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

if __name__ == "__main__":
    set_seed(42)
    args = NYUD_pargs()
    # args = PASCAL_pargs()

    train_data, test_data, dict_users = get_data(args)

    mask, task_num = get_mask(args, args.min_task, args.task_num)

    FedList = [FedPMT(args, train_data, test_data, dict_users, mask)]
    FedLabels = ['FedPMT']

    losses, accs, acc_single = [[] for _ in range(len(FedList))], [[] for _ in range(len(FedList))], [[] for _ in range(len(FedList))]

    for epoch in range(1, args.epochs + 1):
        m = max(int(args.frac * args.num_users), 1)
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)

        for i, fed in enumerate(FedList):
            loss = fed.train_epoch(epoch, idxs_users)
            losses[i].append({'epoch' : epoch, 'loss' : loss})
            print(FedLabels[i], "\tepoch", epoch, ": loss =", {k : format(v, '.2f') for k, v in loss.items()})
        with open(os.path.join(args.result_dir, "loss.json"), 'w') as f:
            json.dump(losses, f)
        plt_loss(args, losses, FedLabels)

        if epoch % 5 == 0:
            for i, fed in enumerate(FedList):
                print(FedLabels[i])
                acc = fed.test()
                accs[i].append({'epoch' : epoch, 'eval_result' : acc})
            with open(os.path.join(args.result_dir, "eval.json"), 'w') as f:
                json.dump(accs, f)
            plt_eval(args, accs, FedLabels, 'eval/')
            prt_delta_m(args, accs)
            fed.save_model(epoch, FedLabels[i])