import argparse
import cv2
import os

def NYUD_pargs(is_print=True):
    parser = argparse.ArgumentParser(description="FedPMT")
    parser.add_argument("-db_name", default="NYUDv2")
    parser.add_argument("-data_dir", default="../data_o/")
    parser.add_argument("-save_dir", default="./save/")
    parser.add_argument("-SCALE", default=(448,576))
    parser.add_argument("-v", "--version", default='')
    parser.add_argument("-save", type=bool, default=True)
    parser.add_argument("-out_epoch", type=int, default=100)

    parser.add_argument("-epochs", default=100, type=int)
    parser.add_argument("-num_users", default=50, type=int)
    parser.add_argument('-frac', type=float, default=0.1, help="the fraction of clients: C")
    parser.add_argument('-local_ep', type=int, default=5, help="the number of local epochs: E")
    parser.add_argument('-local_bs', type=int, default=8, help="local batch size: B")
    parser.add_argument('-valBatch', type=int, default=16, help="test batch size")
    
    parser.add_argument('-optim', default="Adam", help="optimizer")
    parser.add_argument('-lr', type=float, default=5e-4, help="learning rate")
    parser.add_argument('-min_lr', type=float, default=0, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum (default: 0.5)")
    parser.add_argument('--weight_decay', type=float, default=5e-4, help="SGD weight_decay")

    parser.add_argument("-TASKS", default=["semseg", "depth", "normals", "edge"])
    parser.add_argument("-criteria", default={"semseg" : 'mIoU', "depth" : 'rmse', "normals" : 'mean', "edge" : 'loss'})
    parser.add_argument("-criteria_flag", default={"semseg" : 1, "depth" : -1, "normals" : -1, "edge" : 0})
    parser.add_argument("-FLAGVALS", default={"image": cv2.INTER_CUBIC, "semseg" : cv2.INTER_NEAREST, "depth" : cv2.INTER_NEAREST, "normals" : cv2.INTER_CUBIC, "edge" : cv2.INTER_NEAREST})
    parser.add_argument("-INFER_FLAGVALS", default={"semseg" : cv2.INTER_NEAREST, "depth" : cv2.INTER_LINEAR, "normals" : cv2.INTER_LINEAR, "edge" : cv2.INTER_LINEAR})
    parser.add_argument("-TASK_NUM_OUTPUT", default={"semseg" : 40, "depth" : 1, "normals" : 3, "edge" : 1})

    args = parser.parse_args()

    args.task_num = len(args.TASKS)

    if not os.path.exists(args.save_dir):
        os.mkdir(args.save_dir)

    args.out_dir = os.path.join(args.save_dir, args.version)
    if not os.path.exists(args.out_dir):
        os.mkdir(args.out_dir)

    args.result_dir = args.out_dir
    args.model_dir = os.path.join(args.out_dir, 'model')
    if not os.path.exists(args.model_dir):
        os.mkdir(args.model_dir)

    args.save_img_out_dir = os.path.join(args.out_dir, 'save_img_out')
    if not os.path.exists(args.save_img_out_dir):
        os.mkdir(args.save_img_out_dir)

    if is_print:
        for k,v in sorted(vars(args).items()):
            print(k,'=',v)

    return args


def PASCAL_pargs(is_print=True):
    parser = argparse.ArgumentParser(description="FedPMT")
    parser.add_argument("-db_name", default="PASCALContext")
    parser.add_argument("-data_dir", default="../data_o/")
    parser.add_argument("-save_dir", default="./save/")
    parser.add_argument("-SCALE", default=(512, 512))
    parser.add_argument("-SCALE_MINI", default=(128, 128))
    parser.add_argument("-v", "--version", default='')
    parser.add_argument("-save", type=bool, default=True)
    parser.add_argument("-out_epoch", type=int, default=60)

    parser.add_argument("-epochs", default=60, type=int)
    parser.add_argument("-num_users", default=313, type=int)
    parser.add_argument('-frac', type=float, default=0.1, help="the fraction of clients: C")
    parser.add_argument('-local_ep', type=int, default=5, help="the number of local epochs: E")
    parser.add_argument('-local_bs', type=int, default=8, help="local batch size: B")
    parser.add_argument('-valBatch', type=int, default=16, help="test batch size")
    
    parser.add_argument('-optim', default="Adam", help="optimizer")
    parser.add_argument('-lr', type=float, default=5e-4, help="learning rate")
    parser.add_argument('-min_lr', type=float, default=0, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum (default: 0.5)")
    parser.add_argument('--weight_decay', type=float, default=5e-4, help="SGD weight_decay")

    parser.add_argument("-TASKS", default=["edge", "human_parts", "semseg", "normals", "sal"])
    parser.add_argument("-criteria", default={"edge" : 'osdF', "human_parts" : 'mIoU', "semseg" : 'mIoU', "normals" : 'mean', "sal" : 'maxF'})
    parser.add_argument("-criteria_flag", default={"edge" : 0, "human_parts" : 1, "semseg" : 1, "normals" : -1, "sal" : 1})
    parser.add_argument("-TASK_TMP_OUTPUT", default={"edge" : 10, "human_parts" : 80, "semseg" : 80, "normals" : 30, "sal" : 20})
    parser.add_argument("-TASK_NUM_OUTPUT", default={"edge" : 1, "human_parts" : 7, "semseg" : 21, "normals" : 3, "sal" : 2})
    parser.add_argument("-INFER_FLAGVALS", default={"edge" : cv2.INTER_LINEAR, "human_parts" : cv2.INTER_NEAREST, "semseg" : cv2.INTER_NEAREST, "normals" : cv2.INTER_LINEAR, "sal" : cv2.INTER_LINEAR})
    parser.add_argument("-FLAGVALS", default={"image": cv2.INTER_CUBIC, "edge" : cv2.INTER_NEAREST, "human_parts" : cv2.INTER_NEAREST, "semseg" : cv2.INTER_NEAREST, "normals" : cv2.INTER_CUBIC, "sal" : cv2.INTER_NEAREST})

    args = parser.parse_args()

    args.task_num = len(args.TASKS)

    if not os.path.exists(args.save_dir):
        os.mkdir(args.save_dir)

    args.out_dir = os.path.join(args.save_dir, args.version)
    if not os.path.exists(args.out_dir):
        os.mkdir(args.out_dir)

    args.result_dir = args.out_dir
    args.model_dir = os.path.join(args.out_dir, 'model')
    if not os.path.exists(args.model_dir):
        os.mkdir(args.model_dir)

    args.save_img_out_dir = os.path.join(args.out_dir, 'save_img_out')
    if not os.path.exists(args.save_img_out_dir):
        os.mkdir(args.save_img_out_dir)

    if is_print:
        for k,v in sorted(vars(args).items()):
            print(k,'=',v)

    return args


if __name__ == "__main__":
    args = NYUD_pargs()
