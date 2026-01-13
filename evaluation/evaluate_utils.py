# This code is referenced from MTI-Net
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import os
import cv2
import torch
import imageio
import numpy as np
from tqdm import tqdm
import scipy.io as sio
import torch.nn.functional as F


class PerformanceMeter(object):
    """ A general performance meter which shows performance across one or more tasks """
    def __init__(self, db_name, tasks):
        self.database = db_name
        self.tasks = tasks
        self.meters = {t: get_single_task_meter(self.database, t) for t in self.tasks}

    def reset(self):
        for t in self.tasks:
            self.meters[t].reset()

    def update(self, pred, gt):
        for t in pred.keys():
            self.meters[t].update(pred[t], gt[t])

    def get_score(self, verbose=True):
        eval_dict = {}
        for t in self.tasks:
            eval_dict[t] = self.meters[t].get_score(verbose)

        return eval_dict


def get_single_task_meter(database, task):
    """ Retrieve a meter to measure the single-task performance """

    # ignore index based on transforms.AddIgnoreRegions
    if task == 'semseg':
        from evaluation.eval_semseg import SemsegMeter
        return SemsegMeter(database, ignore_idx=255)

    elif task == 'human_parts':
        from evaluation.eval_human_parts import HumanPartsMeter
        return HumanPartsMeter(database, ignore_idx=255)

    elif task == 'normals':
        from evaluation.eval_normals import NormalsMeter
        return NormalsMeter(ignore_index=255) 

    elif task == 'sal':
        from evaluation.eval_sal import  SaliencyMeter
        return SaliencyMeter(ignore_index=255, threshold_step=0.05, beta_squared=0.3)

    elif task == 'depth':
        from evaluation.eval_depth import DepthMeter
        return DepthMeter(ignore_index=255) 

    elif task == 'edge': # just for reference
        from evaluation.eval_edge import EdgeMeter
        return EdgeMeter(pos_weight=0.95, ignore_index=255)

    else:
        raise NotImplementedError


def calculate_multi_task_performance(eval_dict, single_task_dict):
    assert(set(eval_dict.keys()) == set(single_task_dict.keys()))
    tasks = eval_dict.keys()
    num_tasks = len(tasks)    
    mtl_performance = 0.0

    for task in tasks:
        mtl = eval_dict[task]
        stl = single_task_dict[task]
        
        if task == 'depth': # rmse lower is better
            mtl_performance -= (mtl['rmse'] - stl['rmse'])/stl['rmse']

        elif task in ['semseg', 'sal', 'human_parts']: # mIoU higher is better
            mtl_performance += (mtl['mIoU'] - stl['mIoU'])/stl['mIoU']

        elif task == 'normals': # mean error lower is better
            mtl_performance -= (mtl['mean'] - stl['mean'])/stl['mean']

        elif task == 'edge': # odsF higher is better
            mtl_performance += (mtl['odsF'] - stl['odsF'])/stl['odsF']

        else:
            raise NotImplementedError

    return mtl_performance / num_tasks


def get_output(output, task):
    """Borrow from MTI-Net"""
    
    if task == 'normals':
        output = output.permute(0, 2, 3, 1)
        output = (F.normalize(output, p = 2, dim = 3) + 1.0) * 255 / 2.0
    
    elif task in {'semseg'}:
        output = output.permute(0, 2, 3, 1)
        _, output = torch.max(output, dim=3)

    elif task in {'human_parts'}:
        output = output.permute(0, 2, 3, 1)
        _, output = torch.max(output, dim=3)
    
    elif task in {'edge'}:
        output = output.permute(0, 2, 3, 1)
        # output = 255 * torch.sigmoid(output.squeeze(1))
        output = torch.squeeze(255 * 1 / (1 + torch.exp(-output)))

    elif task in {'sal'}:
        output = output.permute(0, 2, 3, 1)
        output = F.softmax(output, dim=3)[:, :, :, 1] *255 # torch.squeeze(255 * 1 / (1 + torch.exp(-output)))
    
    elif task in {'depth'}:
        output.clamp_(min=0.)
        output = output.permute(0, 2, 3, 1)
    
    else:
        raise ValueError('Select one of the valid tasks')
    
    return output



@torch.no_grad()
def save_model_predictions(args, val_loader, model):
    """ Save model predictions for all tasks """

    # print('Save model predictions to {}'.format(args.save_dir))
    model.eval()
    tasks = args.TASKS
    save_dirs = {task: os.path.join(args.save_dir, task) for task in tasks}
    for save_dir in save_dirs.values():
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    with tqdm(total= len(val_loader)) as _tqdm:
        for ii, sample in enumerate(val_loader):
            _tqdm.set_description('save output')
            sample, img_id, img_size = sample
            inputs = sample['image'].cuda(non_blocking=True)
            output = model(inputs)
    
            for task in args.TASKS:
                output_task = get_output(output[task], task).cpu().data.numpy()
                for jj in range(int(inputs.size()[0])):
                    if len(sample[task][jj].unique()) == 1 and sample[task][jj].unique() == 255:
                        continue
                    fname = img_id[jj]
                    result = cv2.resize(output_task[jj], dsize=(img_size[1][jj].item(), img_size[0][jj].item()), interpolation=args.INFER_FLAGVALS[task])
                    if task == 'depth':
                        sio.savemat(os.path.join(save_dirs[task], fname + '.mat'), {'depth': result})
                    else:
                        imageio.imwrite(os.path.join(save_dirs[task], fname + '.png'), result.astype(np.uint8))
            _tqdm.update(1)

@torch.no_grad()
def save_model_pred_for_one_task(args, sample, output, save_dirs, task=None, epoch=None):
    """ Save model predictions for one task"""

    inputs, meta = sample['image'].cuda(non_blocking=True), sample['meta']
    output_task = get_output(output[task], task)

    for jj in range(int(inputs.size()[0])):
        if len(sample[task][jj].unique()) == 1 and sample[task][jj].unique() == 255:
            continue
        fname = meta['img_name'][jj]

        im_height = meta['img_size'][jj][0]
        im_width = meta['img_size'][jj][1]
        pred = output_task[jj] # (H, W) or (H, W, C)
        # if we used padding on the input, we crop the prediction accordingly
        if (im_height, im_width) != pred.shape[:2]:
            delta_height = max(pred.shape[0] - im_height, 0)
            delta_width = max(pred.shape[1] - im_width, 0)
            if delta_height > 0 or delta_width > 0:
                # deprecated by python
                # height_location = [delta_height // 2,
                #                    (delta_height // 2) + im_height]
                # width_location = [delta_width // 2,
                #                   (delta_width // 2) + im_width]
                height_begin = torch.div(delta_height, 2, rounding_mode="trunc")
                height_location = [height_begin, height_begin + im_height]
                width_begin =torch.div(delta_width, 2, rounding_mode="trunc")
                width_location = [width_begin, width_begin + im_width]
                pred = pred[height_location[0]:height_location[1],
                            width_location[0]:width_location[1]]
        assert pred.shape[:2] == (im_height, im_width)
        if pred.ndim == 3:
            raise
        result = pred.cpu().numpy()
        if task == 'depth':
            sio.savemat(os.path.join(save_dirs[task], fname + '.mat'), {'depth': result})
        else:
            imageio.imwrite(os.path.join(save_dirs[task], fname + '.png'), result.astype(np.uint8))