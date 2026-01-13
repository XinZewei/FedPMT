import os
import json
import matplotlib.pyplot as plt

def get_loss(L, task):
    ans = {}
    for t in task:
        ans[t] = []
    for x in L:
        for t in task:
            ans[t].append(x['loss'][t])
    return ans

def get_eval(E, args):
    ans = {k : [] for k in args.TASKS}
    for x in E:
        for k in args.TASKS:
            ans[k].append(x['eval_result'][k][args.criteria[k]])
    return ans

def plt_loss(args, L, labels):
    task = L[0][0]['loss'].keys()
    L = [get_loss(_x, task) for _x in L]

    for k in task:
        plts(args, [l[k] for l in L], 'loss/', k + '_loss', labels)

def plt_eval(args, E, labels, dirs):
    E = [get_eval(_x, args) for _x in E]

    for k in args.TASKS:
        plts(args, [e[k] for e in E], dirs, k + '_' + args.criteria[k], labels, 5)
        
def plts(args, Y, dir, name, labels, times = 1):
    x = [(i + 1) * times for i in range(len(Y[0]))]
    plt.figure()
    plt.xlabel('epoch')
    plt.ylabel(name)
    for i, y in enumerate(Y):
        plt.plot(x, y, label=labels[i])
    plt.legend()
    path = os.path.join(args.result_dir, dir)
    if not os.path.exists(path):
        os.mkdir(path)
    plt.savefig(os.path.join(path, name + '.png'))
    plt.close()

def prt_delta_m(args, E):
    b = E[0][-1]['eval_result']    # baseline
    ans = []
    for i in range(len(E)):
        tmp = 0.
        for t,c in E[i][-1]['eval_result'].items():
            tmp += args.criteria_flag[t] * (c[args.criteria[t]] - b[t][args.criteria[t]]) / b[t][args.criteria[t]] * 100
        ans.append(tmp / len(args.TASKS))
    return ans


if __name__ == "__main__":
    with open('result/eval.json') as f:
        eval = json.load(f)
    print(eval)

    with open('result/loss.json') as f:
        loss = json.load(f)
    # plt_loss(loss)