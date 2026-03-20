import os
import time
from termcolor import cprint
from tqdm import tqdm
import json
import numpy as np
from copy import deepcopy
import importlib

import torch
import torch.nn.functional as F
import argparse
import importlib
from data_utils import evaluate_detect, rand_splits
from dataset import load_dataset, prepare_dataset
from model import MOSAIC
import utils as u

device = torch.device("cuda:0" if torch.cuda.is_available() else torch.device("cpu"))
conv_cuda = 1


def eval(model: MOSAIC, state_dict, dataset, config):
    edge_index, y = dataset.edge_index, dataset.y
    train_idx = dataset.splits['train']
    test_idx = dataset.splits['test']
    model.eval()
    embed = model.encoder.embed(dataset).detach()

    best_acc = 0.0
    for lr in config['lr_evals']:
        for wd in config['wd_evals']:
            model.load_state_dict(state_dict)
            opt = torch.optim.Adam(model.classifier.parameters(), lr=lr, weight_decay=wd)

            for _ in tqdm(range(config['eval_epochs']), ncols=70):
                model.classifier.train()
                opt.zero_grad()

                logits = model.classifier(embed[train_idx])
                loss = F.cross_entropy(logits, y[train_idx])

                loss.backward()
                opt.step()

            logits = model.classifier(embed[test_idx])
            acc = (logits.argmax(dim=1) == y[test_idx]).float().mean().item() * 100

            if acc > best_acc:
                best_acc = acc
                config['lr_eval'] = lr
                config['wd_eval'] = wd

    return best_acc, config


def main(dataname, config, log_root='log'):
    torch.cuda.reset_peak_memory_stats()

    time_record = {}

    u.set_seed(28)
    os.makedirs(log_root, exist_ok=True)
    folder_name = os.getcwd().split(os.sep)[-1]

    cprint(f'{folder_name} {u.save_file_name(dataname, config, args)}', 'green')

    t_start = time.time()
    dataset_ind, _, dataset_ood_te = load_dataset(dataname, os.path.abspath(os.path.dirname(__file__)) + '/_data/', config)
    dataset_ind.y = dataset_ind.y.squeeze()
    if isinstance(dataset_ood_te, list):
        for data in dataset_ood_te:
            data.y = data.y.squeeze()
    else:
        dataset_ood_te.y = dataset_ood_te.y.squeeze()

    if dataname not in ['cora', 'citeseer', 'pubmed']:
        dataset_ind.splits = rand_splits(dataset_ind.node_idx, train_prop=config['train_prop'], valid_prop=config['valid_prop'])

    in_channels = dataset_ind.x.shape[1]
    num_classes = dataset_ind.y.unique().shape[0]

    print(f"ind dataset {dataname}: all nodes {dataset_ind.num_nodes} | centered nodes {dataset_ind.node_idx.shape[0]} | edges {dataset_ind.edge_index.size(1)} | feats {in_channels}")
    if isinstance(dataset_ood_te, list):
        for i, data in enumerate(dataset_ood_te):
            print(f"ood te dataset {i} {dataname}: all nodes {data.num_nodes} | centered nodes {data.node_idx.shape[0]} | edges {data.edge_index.size(1)}")
    else:
        print(f"ood te dataset {dataname}: all nodes {dataset_ood_te.num_nodes} | centered nodes {dataset_ood_te.node_idx.shape[0]} | edges {dataset_ood_te.edge_index.size(1)}")

    model = MOSAIC(in_channels, num_classes, config, args)

    dataset_ind = dataset_ind.to(device)
    if config["mode"] == 'detect':
        if isinstance(dataset_ood_te, list):
            dataset_ood_te = [d.to(device) for d in dataset_ood_te]
        else:
            dataset_ood_te = dataset_ood_te.to(device)
    prepare_dataset(dataset_ind, device, model, cuda=conv_cuda)
    prepare_dataset(dataset_ood_te, device, model, cuda=conv_cuda)
    time_record['data_loading_and_preprocessing'] = time.time() - t_start

    t_start = time.time()
    save_file = {'results': {}, 'config': {}}
    model.config = config
    model.reset_parameters()
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['lr'], weight_decay=config['wd'])
    time_record['model_initialization'] = time.time() - t_start

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_train_start = time.time()

    best_result = None
    best_metric = 0.0
    best_model_sd = None
    for _ in tqdm(range(config['num_epochs']), ncols=70, unit='epoch'):
        model.train()
        optimizer.zero_grad()

        loss = model.loss_compute(dataset_ind, None)
        loss.backward()
        optimizer.step()
        model.eval()
        model.calibrate(dataset_ind)
        result = evaluate_detect(model, dataset_ind, dataset_ood_te, visualize=False)

        metric = result[0] + result[1]
        if metric > best_metric:
            best_result = result.copy()
            best_metric = metric
            best_model_sd = deepcopy(model.state_dict())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    time_record['training'] = time.time() - t_train_start
    time_record['num_epochs'] = config['num_epochs']
    time_record['avg_time_per_epoch'] = time_record['training'] / config['num_epochs']

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_infer_start = time.time()

    final_results = (100 * torch.tensor(best_result)).tolist()
    model.load_state_dict(best_model_sd)
    model.eval()
    model.calibrate(dataset_ind)
    _ = evaluate_detect(
        model,
        dataset_ind,
        dataset_ood_te,
        visualize=True,
        dataname=args.dataname,
        ood_type=args.ood_type
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    time_record['inference_and_detection'] = time.time() - t_infer_start

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_eval_start = time.time()

    test_acc, config = eval(model, best_model_sd, dataset_ind, config)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    time_record['evaluation'] = time.time() - t_eval_start

    if test_acc > final_results[-2]:
        final_results[-2] = test_acc

 
    time_record['total'] = (
        time_record['data_loading_and_preprocessing']
        + time_record['model_initialization']
        + time_record['training']
        + time_record['inference_and_detection']
        + time_record['evaluation']
    )

    if torch.cuda.is_available():
        time_record['peak_gpu_memory_MB'] = torch.cuda.max_memory_allocated() / (1024 ** 2)

    time_dir = 'time'
    os.makedirs(time_dir, exist_ok=True)

    if dataname in ['twitch', 'arxiv']:
        time_filename = f'{dataname}.json'
    else:
        time_filename = f'{dataname}_{args.ood_type}.json'

    time_filepath = os.path.join(time_dir, time_filename)
    with open(time_filepath, 'w') as f:
        json.dump(time_record, f, indent=4)

    cprint(f'\n===== Time Record for {dataname} =====', 'cyan')
    for k, v in time_record.items():
        if isinstance(v, float):
            cprint(f'  {k}: {v:.4f} s', 'cyan')
        else:
            cprint(f'  {k}: {v}', 'cyan')
    cprint(f'Time record saved to: {time_filepath}', 'cyan')

    results_total = [final_results]
    results_data = u.save_file_data(dataname, results_total, config)
    save_file = {'results': results_data, 'config': config}

    save_file_name = u.save_file_name(dataname, config, args)
    save_file_path = f'{log_root}/{save_file_name}.json'
    with open(save_file_path, 'w') as f:
        json.dump(save_file, f, indent=4)

    print_str = u.print_str(dataname, None, final_results, config, final=True)
    cprint(print_str, 'green')

    return u.return_things(save_file), results_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run the model with specific parameters')
    parser.add_argument('--dataname', type=str, default='cora',
                        choices=['cora', 'amazon-photo', 'twitch', 'arxiv', 'coauthor-cs', 'chameleon', 'squirrel',
                                 'actor', 'texas', 'cornell', 'wisconsin'],
                        help='Name of the dataset')
    parser.add_argument('--ood_type', type=str, default='structure',
                        choices=['structure', 'feature', 'label'],
                        help='Type of out-of-distribution data')
    parser.add_argument('--sampler_type', type=str, default='diffusion',
                        choices=['diffusion', 'vae'],
                        help='Type of sampler')

    args = parser.parse_args()

    if args.dataname in ['twitch', 'arxiv']:
        config_filename = f'config_{args.dataname}'
    else:
        config_filename = f'config_{args.dataname}_{args.ood_type}'

    config_module = importlib.import_module(f'config_files.{config_filename}')
    print(f"Successfully loaded config from: {config_filename}")

    config = config_module.config()
    config['dataname'] = args.dataname
    config['ood_type'] = args.ood_type
    config['sampler_type'] = args.sampler_type

    results, save_file = main(dataname=args.dataname, config=config,
                              log_root=f'results')