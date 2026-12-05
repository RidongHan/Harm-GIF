import os
import time
import json
import torch
import torch.nn as nn
from tqdm import tqdm
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from dataset import convert_onehot
from model import *


def seed(config):
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.deterministic = True


def constrcut_model(config):
    ablation = getattr(config, 'ablation', 'full')
    if config.model_name == "clip":
        model = AblationCLIP(config).to(config.device)
    elif config.model_name == "Fusion":
        model = AblationFusion(config).to(config.device)
    return model


def build_optimizer(model, config):
    pretrained_keys = {'model.', 'cv_model.', 'nlp_model.'}
    ft_params, new_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(name.startswith(k) for k in pretrained_keys):
            ft_params.append(param)
        else:
            new_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': ft_params, 'lr': config.lr_plms},
        {'params': new_params, 'lr': config.lr_other}
    ], weight_decay=config.weight_decay)
    return optimizer


def train(config, train_iter, dev_iter, test_iter):

    os.makedirs(config.log_path, exist_ok=True)
    os.makedirs(config.result_path, exist_ok=True)
    os.makedirs(config.checkpoint_path, exist_ok=True)

    log_dir = os.path.join(config.log_path)
    timestamp_str = '-'.join([str(i) for i in list(time.localtime(time.time()))[:6]])
    log_name = '{}_{}_{}_topk_{}_frames_{}_ablation_{}.log'.format(
        timestamp_str,
        config.model_name,
        config.task_name,
        config.top_k,
        config.frame_count,
        config.ablation)
    log_path = os.path.join(log_dir, log_name)
    log_f = open(log_path, 'w', encoding='utf-8')

    def log_print(msg):
        print(msg)
        log_f.write(str(msg) + '\n')
        log_f.flush()

    log_print("=" * 60)
    log_print("Log file: {}".format(log_path))
    log_print("Model: {}, Task: {}, Ablation: {}".format(config.model_name, config.task_name, config.ablation))
    log_print("Seed: {}, Pad_size: {}, Frame_count: {}".format(config.seed, config.pad_size, config.frame_count))
    log_print("Dropout_classifier: {}, Dropout_rnn: {}".format(config.dropout_classifier, config.dropout_rnn))
    log_print("LR_plms: {}, LR_other: {}, Weight_decay: {}".format(config.lr_plms, config.lr_other, config.weight_decay))
    log_print("Num_epochs: {}, Num_warm: {}, Patience: {}".format(config.num_epochs, config.num_warm, config.patience))
    log_print("Batch_size: {}, Score_key: {}".format(config.batch_size, config.score_key))
    log_print("Top-K: {}, K_radio: {}, Temporal Layers: {}".format(config.top_k, config.k_radio, config.temporal_layers))
    log_print("Device: {}".format(config.device))
    log_print("=" * 60)


    model = constrcut_model(config=config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log_print("Total params: {:.2f}M, Trainable: {:.2f}M".format(total_params / 1e6, trainable_params / 1e6))

    model_name = '{}_{}_{}_topk_{}_frames_{}_ablation_{}'.format(
        timestamp_str,
        config.model_name,
        config.task_name,
        config.top_k,
        config.frame_count,
        config.ablation
    )
    model_optimizer = build_optimizer(model, config)

    loss_fn = nn.BCEWithLogitsLoss()
    max_score = 0
    max_epoch = 0
    patience_cnt = 0
    max_dev_scores = ''
    max_test_scores = ''

    for epoch in range(config.num_epochs):
        model.train()
        start_time = time.time()
        log_print("Model is training in epoch {}".format(epoch))
        loss_all = 0.
        preds = []
        labels = []

        for batch in tqdm(train_iter, desc='Training', colour='MAGENTA'):
            model.zero_grad()
            logit = model(**batch).cpu()

            if config.task_name == "task_1":
                label = batch['label']
                pred_ids = get_pred_ids(config, logit)
            else:
                label = batch['type_label']
                pred_ids = get_pred_ids_task2(config, logit)

            loss = loss_fn(logit, label.float())
            preds.extend(pred_ids)
            true_ids = torch.argmax(label, dim=-1).detach().numpy().tolist()
            labels.extend(true_ids)

            loss_all += loss.item()
            model_optimizer.zero_grad()
            loss.backward()
            model_optimizer.step()

        end_time = time.time()
        log_print("Epoch {} took: {:.1f} min".format(epoch, (end_time - start_time) / 60.))

        if epoch >= config.num_warm:
            log_print("Evaluation for epoch {}".format(epoch))
            model.eval()
            trn_scores = get_scores(preds, labels, loss_all, len(train_iter), data_name="TRAIN", log_print=log_print)
            dev_scores, _ = eval(config, model, loss_fn, dev_iter, data_name='DEV', log_print=log_print)
            test_scores, _ = eval(config, model, loss_fn, test_iter, data_name='TEST', log_print=log_print)

            score_file = os.path.join(config.result_path, f"{model_name}.all_scores.txt")
            with open(score_file, 'a', encoding='utf‑8') as f:
                f.write(' ==================================================  Epoch: {}  ==================================================\n'.format(epoch))
                f.write('TrainScore: \n{}\nDEVScore: \n{}\nTESTScore: \n{}\n'.format(
                    json.dumps(trn_scores), json.dumps(dev_scores), json.dumps(test_scores)))

                max_score, max_epoch, patience_cnt, max_dev_scores, max_test_scores = save_best(
                    config, epoch, model_name, model, dev_scores, test_scores,
                    max_score, max_epoch, patience_cnt, max_dev_scores, max_test_scores, log_print=log_print)

                f.write('Current Max {}: {} from Epoch: {}\n'.format(str(config.score_key), str(max_score), str(max_epoch)))
                f.flush()

        if patience_cnt == config.patience:
            log_print("Early stopping triggered at epoch {}".format(epoch))
            break

    log_print('\n============  FINAL TEST (BEST model)  ============')
    log_print('DEV-SCORE: \n{}'.format(json.dumps(max_dev_scores, indent=2)))
    log_print('TEST-SCORE: \n{}'.format(json.dumps(max_test_scores, indent=2)))
    log_print("=" * 60)
    log_print("Training finished. Best {}: {} at Epoch {}".format(config.score_key, max_score, max_epoch))
    log_f.close()

    score_file = os.path.join(config.result_path, f"{model_name}.all_scores.txt")
    with open(score_file, 'a', encoding='utf‑8') as f:
        f.write(' ==================================================  TEST with BEST checkpoint  ==================================================\n')
        f.write('DEV-SCORE: \n{}\n'.format(json.dumps(max_dev_scores)))
        f.write('TEST-SCORE: \n{}\n'.format(json.dumps(max_test_scores)))
        f.flush()


def get_pred_ids(config, logit):
    results = torch.max(logit.data, 1)[1].cpu().numpy().tolist()
    return results


def get_pred_ids_task2(config, logit):
    logit_ = torch.sigmoid(logit)
    results = torch.max(logit_.data, 1)[1].cpu().numpy().tolist()
    return results


def output_preds(logit):
    results = torch.max(logit.data, 1)[1].cpu().numpy().tolist()
    return results


def get_scores(all_preds, all_labels, loss_all, length, data_name, log_print=None):
    score_dict = dict()
    f1_micro = f1_score(all_preds, all_labels, average='micro')
    f1_macro = f1_score(all_preds, all_labels, average='macro')
    acc = accuracy_score(all_preds, all_labels)
    all_f1 = f1_score(all_preds, all_labels, average=None)
    pre = precision_score(all_preds, all_labels, average='macro')
    recall = recall_score(all_preds, all_labels, average='macro')

    score_dict['precision'] = round(pre, 6)
    score_dict['recall'] = round(recall, 6)
    score_dict['F1_macro'] = round(f1_macro, 6)
    score_dict['all_f1'] = [round(f_i, 6) for f_i in all_f1.tolist()]
    score_dict['accuracy'] = round(acc, 6)
    score_dict['F1_micro'] = round(f1_micro, 6)
    score_dict['all_loss'] = round(loss_all / length, 6)

    msg = "Evaling on \"{}\" data\n{}".format(data_name, json.dumps(score_dict))
    if log_print:
        log_print(msg)
    else:
        print(msg)
    return score_dict


def eval(config, model, loss_fn, dev_iter, data_name='DEV', log_print=None):
    loss_all = 0.
    preds = []
    labels = []

    for batch in tqdm(dev_iter, desc='Evaling', colour='CYAN'):
        with torch.no_grad():
            logit = model(**batch).cpu()

            if config.task_name == "task_1":
                label = batch['label']
                pred_ids = get_pred_ids(config, logit)
            else:
                label = batch['type_label']
                pred_ids = get_pred_ids_task2(config, logit)

            loss = loss_fn(logit, label.float())
            preds.extend(pred_ids)
            true_ids = torch.argmax(label, dim=-1).detach().numpy().tolist()
            labels.extend(true_ids)
            loss_all += loss.item()

    dev_scores = get_scores(preds, labels, loss_all, len(dev_iter), data_name=data_name, log_print=log_print)
    return dev_scores, preds


def save_best(config, epoch, model_name, model, dev_score, test_score,
              max_score, max_epoch, patience_cnt=0, max_dev_scores='', max_test_scores='', log_print=None):
    score_key = config.score_key
    if score_key in ["precision", "recall", "F1_macro", "accuracy", "F1_micro"]:
        curr_score = dev_score[score_key]
    elif score_key == 'mean':
        curr_score = (dev_score['precision'] + dev_score['recall'] + dev_score['F1_macro'] + dev_score['F1_micro']) / 4.0
    else:
        msg = "Score-Key Error: No Support Score-Key !!!"
        if log_print:
            log_print(msg)
        else:
            print(msg)
        exit()

    if curr_score > max_score:
        patience_cnt = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
        }, '{}/ckp-{}-{}.tar'.format(config.checkpoint_path, model_name, 'BEST'))
        max_score = curr_score
        max_epoch = epoch
        max_dev_scores = dev_score
        max_test_scores = test_score
        if log_print:
            log_print(">>> New best model saved! {} = {} at Epoch {}".format(score_key, curr_score, epoch))
    else:
        patience_cnt += 1

    msg = 'The epoch_{} {}: {}\nCurrent max {}: {} from Epoch {}\nPatience_Count: {}\n'.format(
        epoch, score_key, curr_score, score_key, max_score, max_epoch, patience_cnt)
    if log_print:
        log_print(msg)
    else:
        print(msg)

    return max_score, max_epoch, patience_cnt, max_dev_scores, max_test_scores


def test(model, dev_iter, out_csv="preds.csv"):
    preds = []
    labels = []
    for batch in tqdm(dev_iter, desc='Testing', colour='CYAN'):
        with torch.no_grad():
            logit = model(**batch).cpu()
            label = batch['label']
            pred_ids = output_preds(logit)
            preds.extend(pred_ids)
            true_ids = torch.argmax(label, dim=-1).detach().numpy().tolist()
            labels.extend(true_ids)

    df = pd.DataFrame({'true': labels, 'new_pred': preds})
    df.to_csv(out_csv, index=False)
    return preds
