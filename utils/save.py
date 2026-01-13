import os
import torch
import imageio
import numpy as np
from tqdm import tqdm
from PIL import Image
import scipy.io as sio
from evaluation.evaluate_utils import get_output

@torch.no_grad()
def save_model_predictions(args, val_loader, model, path):
    """ Save model predictions for all tasks """

    # print('Save model predictions to {}'.format(args.save_dir))
    model.eval()
    tasks = args.TASKS
    save_dirs = {task: os.path.join(path, task) for task in tasks}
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
                    fname = img_id[jj]
                    if args.db_name == 'NYUDv2':
                        result = output_task[jj][11: 436, 8: 568]
                    else:
                        if len(output_task.shape) == 2:
                            output_task = output_task.reshape(1, 512, 512)
                        dw, dh = (512 - img_size[1][jj].item()) // 2, (512 - img_size[0][jj].item()) // 2
                        result = output_task[jj][dh: dh + img_size[0][jj], dw: dw +  img_size[1][jj].item()]
                    if task == 'depth':
                        sio.savemat(os.path.join(save_dirs[task], fname + '.mat'), {'depth': result})
                    else:
                        imageio.imwrite(os.path.join(save_dirs[task], fname + '.png'), result.astype(np.uint8))
            _tqdm.update(1)

@torch.no_grad()
def save_predictions(task, preds, img_id, img_size, save_dir):
    if task in ['edge', 'sal']:
        preds = 255 * torch.sigmoid(preds.squeeze(1))
    elif task in ['semseg', 'human_parts']:
        preds = torch.argmax(preds, dim=1)
    elif task == 'normals':
        norm = torch.norm(preds, p='fro', dim=1, keepdim=True).expand_as(preds)
        preds = 255 * (preds.div(norm) + 1.0) / 2.0
        preds[norm == 0] = 0
    elif task == 'depth':
        pass
    else:
        raise ValueError
    for idx, pred in enumerate(preds):
        im_height, im_width = img_size[0][idx].item(), img_size[1][idx].item()
        im_name = img_id[idx]
        # if we used padding on the input, we crop the prediction accordingly
        if (im_height, im_width) != pred.shape[-2:]:
            delta_height = max(pred.shape[-2] - im_height, 0)
            delta_width = max(pred.shape[-1] - im_width, 0)
            if delta_height > 0 or delta_width > 0:
                height_location = [delta_height // 2,
                                (delta_height // 2) + im_height]
                width_location = [delta_width // 2,
                                (delta_width // 2) + im_width]
                pred = pred[..., height_location[0]:height_location[1],
                            width_location[0]:width_location[1]]
        assert pred.shape[-2:] == (im_height, im_width)
        if pred.ndim == 3:
            pred = pred.permute(1, 2, 0)
        arr = pred.cpu().numpy()
        if task == 'depth':
            np.save(os.path.join(save_dir, '{}.npy'.format(im_name)), arr)
        else:
            image = Image.fromarray(arr.astype(np.uint8))
            image.save(os.path.join(save_dir, '{}.png'.format(im_name)))

if __name__ == "__main__":
    print()