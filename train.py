import os
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import warnings
warnings.filterwarnings("ignore")

from transformers import logging
logging.set_verbosity_error()

import torch
import argparse
from torch.utils.data import DataLoader
from config import Config_base
from dataset import *
from utils import train, seed
from model import *


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='Fusion', help='Fusion or clip')
    parser.add_argument('--task_name', type=str, default='task_1', help='task_1?')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--pad_size', type=int, default=128, help='maximum pad size of text')
    parser.add_argument('--dropout_classifier', type=float, default=0.3, help='dropout rate of classifier')
    parser.add_argument('--dropout_rnn', type=float, default=0.2, help='dropout rate of rnn input features')
    parser.add_argument('--device', type=str, default='cuda:0', help='GPU name')
    parser.add_argument('--lr_plms', type=float, default=1e-5, help='learning rate of PLMs')
    parser.add_argument('--lr_other', type=float, default=1e-4, help='learning rate of Others')
    parser.add_argument('--weight_decay', type=float, default=2e-3, help='weight dacay')
    parser.add_argument('--num_epochs', type=int, default=20, help='maximum number of epochs')
    parser.add_argument('--num_warm', type=int, default=3, help='number of warm epochs')
    parser.add_argument('--patience', type=int, default=5, help='patience number of epochs')
    parser.add_argument('--batch_size', type=int, default=6, help='batch size')
    parser.add_argument('--score_key', type=str, default='mean', help='evaluation matric')
    
    parser.add_argument('--top_k', type=int, default=3, help='top_k frames')
    parser.add_argument('--k_radio', type=float, default=0.25, help='key frames of all frames')
    parser.add_argument('--temporal_layers', type=int, default=2, help='temporal_layers')
    parser.add_argument('--load_ckp', type=str, default='ckp-add-BEST.tar', help='load checkpoint to evaling')

    parser.add_argument('--ablation', type=str, default='full', 
                        choices=['full','none','text_only','vis_only','fusion_only',
                                 'text_no_gate1','text_no_gate2','text_only_text',
                                 'vis_no_g','vis_no_tra','vis_no_dyn','vis_no_pat','vis_only_g'],
                        help='Ablation experiment mode. full=original model')
    parser.add_argument('--frame_count', type=int, default=15, help='count of max frames')
    parser.add_argument('--num_patches', type=int, default=196, help='vit num patches without cls token') #【新增】
    
    args = parser.parse_args()

    config = Config_base(args.model_name, args.task_name, args.seed, args.pad_size, args.dropout_classifier,
                         args.dropout_rnn, args.device, args.lr_plms, args.lr_other, args.weight_decay,
                         args.num_epochs,  args.num_warm, args.patience, args.batch_size, args.score_key,
                         args.top_k, args.k_radio, args.temporal_layers, args.load_ckp,
                         args.ablation,args.frame_count, args.num_patches) 
    seed(config)

    trn_data = MemeDataset(config, config.train_path)
    val_data = MemeDataset(config, config.val_path)
    test_data = MemeDataset(config, config.test_path)

    print('The size of the Training dataset: {}'.format(len(trn_data)))
    print('The size of the Validation dataset: {}'.format(len(val_data)))
    print('The size of the Test dataset: {}'.format(len(test_data)))

    train_iter = DataLoader(trn_data, batch_size=int(config.batch_size), shuffle=True, collate_fn=mem_collate_fn)
    val_iter = DataLoader(val_data, batch_size=int(config.batch_size), shuffle=False, collate_fn=mem_collate_fn)
    test_iter = DataLoader(test_data, batch_size=int(config.batch_size), shuffle=False, collate_fn=mem_collate_fn)

    train(config, train_iter, val_iter, test_iter)
