import os
import torch
import argparse
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    fix_seed = 2024
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    args = {
        'task_name': 'long_term_forecast',
        'is_training': 1,
        'model_id': 'ls3',
        'model': 'TimesNet',
        'data': 'LS3',
        'root_path': './dataset/landslide3/',
        'data_path': 'tttt.csv',
        'data_paths': ['',''],
        'features': 'MS',
        'target': 'F',
        'freq': 'm',
        'checkpoints': './checkpoints/',
        'seq_len': 7 * 24,
        'label_len': 1 * 24,
        'pred_len': 1 * 24,
        'seasonal_patterns': 'Monthly',
        'inverse': True,
        'mask_rate': 0.25,
        'anomaly_ratio': 0.25,
        'top_k': 5,
        'num_kernels': 6,
        'enc_in': 4,
        'dec_in': 4,
        'c_out': 4,
        'd_model': 128,
        'n_heads': 8,
        'e_layers': 2,
        'd_layers': 1,
        'd_ff': 32,
        'moving_avg': 25,
        'factor': 3,
        'distil': True,
        'dropout': 0.1,
        'embed': 'timeF',
        'activation': 'gelu',
        'output_attention': False,
        'num_workers': 10,
        'itr': 1,
        'train_epochs': 10,
        'batch_size': 32,
        'patience': 3,
        'learning_rate': 0.0001,
        'des': 'Exp',
        'loss': 'MSE',
        'lradj': 'type1',
        'use_amp': False,
        'use_gpu': True if torch.cuda.is_available() else False,
        'gpu': 0,
        'use_multi_gpu': False,
        'devices': '0,1,2,3',
        'p_hidden_dims': [128, 128],
        'p_hidden_layers': 2
    }

    if args['use_gpu'] and args['use_multi_gpu']:
        args['devices'] = args['devices'].replace(' ', '')
        device_ids = args['devices'].split(',')
        args['device_ids'] = [int(id_) for id_ in device_ids]
        args['gpu'] = args['device_ids'][0]


    def dict_to_args(input_dict):
        parser = argparse.ArgumentParser()
        for key, value in input_dict.items():
            # 如果值是列表，则设置 nargs='+' 来接受一个或多个值
            if isinstance(value, list):
                parser.add_argument(f'--{key}', nargs='+', type=type(value[0]), default=value)
            else:
                parser.add_argument(f'--{key}', type=type(value), default=value)
        # 解析命令行参数
        args = parser.parse_args()
        return args

    args = dict_to_args(args)
    print('Args in experiment:')
    print(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    else:
        Exp = Exp_Long_Term_Forecast

    args.model_id = 'ls3_timesnet'
    args.data_path = 'tttt.csv'
    args.data = 'LS3'
    args.is_training = 0

    fix_seed = 2024
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    if args.is_training:
        for ii in range(args.itr):
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_tk{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.top_k,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test3(setting)
            torch.cuda.empty_cache()

    else:
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_tk{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.top_k,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test3(setting, test=1)
        torch.cuda.empty_cache()