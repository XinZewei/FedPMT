# Federated Multi-Task Learning with Cross-Device Heterogeneous Task Subsets

## 1. Introduction

Our computational artifact comprises the implementation code for the FedPMT method, utilizing the NYUD-v2 and PASCAL Context datasets. We train the model by executing the code and subsequently validate our method’s performance. The initial state and method details are configured in `utils/pargs.py`, and the experimental outcomes are displayed in the terminal. Almost all of the experiments in our article are obtained from code under different initial conditions. These results are depicted in the paper as tables or figures. Typically, the figure results provide a consolidated view of a series of experiments.


The federated learning framework we introduce is tailored for cross-device task heterogeneity and is encapsulated in the FedPMT method. The `main.py` is the main program of the code. The `README.md` explains the details of executing code. The `requirements.txt` file enumerates the Python dependencies. Data preprocessing is managed by the `dataset` folder, and the `evaluation` folder oversees performance testing. The `fmtl` folder is the repository for the FedPMT method's core code, with `FedPMT.py` featuring Client and FedPMT classes for federated learning's client-server operations. The `losses` folder contains the algorithm's loss functions, and the `model` folder includes models for testing the method. The models are currently widely used model baselines, employed solely to assess the performance of our federated learning algorithm when using different models, and are not related to the core functionality of our method. Tool functions supporting the method's implementation are located in the `utils` folder, and initial system configurations are set in the `pargs.py` file.

## 2. Dataset

We use the same data (PASCAL-Context and NYUD-v2) as [ATRC](https://github.com/brdav/atrc). You can download the data by:

```bash
wget https://data.vision.ee.ethz.ch/brdavid/atrc/NYUDv2.tar.gz
wget https://data.vision.ee.ethz.ch/brdavid/atrc/PASCALContext.tar.gz
```

You need to specify `data\_dir` as the dataset directory in `utils/args.py`.

## 3. Requirements

For easier usage, we re-implement FedPMT with a clean training framework, and here is a successful path to deploy the recommended environment:

```
conda create -n FedPMT python=3.9.7
conda activate FedPMT
pip3 install -r requirements.txt
```

## 4. Training

First, you need to specify the dataset in `main.py`, that is, set the variable `db_name` to `NYUD-v2` or `PASCAL Context`. The config files are defined in `utils/pargs`, the output directory is also defined in your config file.

To test the performance of our FedPMT method on random task allocation, you can use the following code to train the model:

```
python main.py -model <select_the_model> -v <current_version_name> | tee terminal_out.txt
```

## 5. Special evaluation for boundary detection

We follow previous works and use Matlab-based [SEISM](https://github.com/jponttuset/seism) project to compute the optimal dataset F-measure scores. The evaluation code will save the boundary detection predictions on the disk.

Specifically, identical to ATRC and [ASTMT](https://github.com/facebookresearch/astmt/), we use [maxDist](https://github.com/jponttuset/seism/blob/6af0cad37d40f5b4cbd6ca1d3606ec13b176c351/src/scripts/eval_method.m#L34)=0.0075 for PASCAL-Context and maxDist=0.011 for NYUD-v2. Thresholds for HED (under seism/parameters/HED.txt) are used. ``read_one_cont_png`` is used as IO function in SEISM.

## 6. Acknowledgement

This repository borrows partial codes from [MTI-Net](https://github.com/SimonVandenhende/Multi-Task-Learning-PyTorch), ATRC, ASTMT, and [Multi-Task Learning for Dense Prediction Tasks: A Survey](https://ieeexplore.ieee.org/abstract/document/9336293).


## 7. Citation

```
@article{xin2025federated,
  title={Federated multi-task learning with cross-device heterogeneous task subsets},
  author={Xin, Zewei and Li, Qinya and Niu, Chaoyue and Wu, Fan and Chen, Guihai},
  journal={Journal of Parallel and Distributed Computing},
  pages={105155},
  year={2025},
  publisher={Elsevier}
}
```