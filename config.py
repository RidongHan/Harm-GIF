import torch
from os import path


class Config_base(object):
    def __init__(self, 
                 model_name='Fusion', 
                 task_name='task_1', 
                 seed=42, 
                 pad_size=128,
                 dropout_classifier=0.3,
                 dropout_rnn=0.2,
                 device='cuda:0',
                 lr_plms=1e-5, 
                 lr_other=1e-4,
                 weight_decay=2e-3,
                 num_epochs=20, 
                 num_warm=0,
                 patience=5,
                 batch_size=6,
                 score_key='mean',
                 top_k=3,
                 k_radio = 0.25,
                 temporal_layers=2,
                 load_ckp='*.tar',
                 ablation='full',
                 frame_count=16,
                 num_patches=196):

        self.model_name = model_name
        self.task_name = task_name
        self.vit_path = "google/vit-base-patch16-224"
        self.roberta_path = "hfl/chinese-roberta-wwm-ext"
        self.clip_path = "OFA-Sys/chinese-clip-vit-base-patch16"

        if self.model_name == "clip":               
            self.hidden_dim = 512
        else:
            self.hidden_dim = 768 
        
        self.meme_path = path.dirname(__file__) + '/data/gif/'          
        self.train_path = path.dirname(__file__) + '/data/train.json'
        self.val_path = path.dirname(__file__) + '/data/val.json'
        self.test_path = path.dirname(__file__)+'/data/test.json'
        self.result_path = path.dirname(__file__)+'/result'   
        self.log_path = path.dirname(__file__)+'/logs'
        self.checkpoint_path=path.dirname(__file__)+'/saved_dict'
        self.data_path = self.checkpoint_path + '/' + self.model_name + '_data.tar'
        
        if self.task_name == "task_1":
            self.num_classes = 2
        else:
            self.num_classes = 5

        self.seed = seed
        self.pad_size = pad_size

        self.dropout_classifier = dropout_classifier
        self.dropout_rnn = dropout_rnn
        
        self.top_k = top_k               
        self.k_radio = k_radio
        self.temporal_layers = temporal_layers 
        
        self.ablation = ablation           

        self.device = torch.device(device)
        self.lr_plms = lr_plms
        self.lr_other = lr_other
        self.weight_decay = weight_decay
        self.num_epochs = num_epochs
        self.num_warm = num_warm
        self.patience = patience
        self.batch_size = batch_size

        self.score_key = score_key
        self.load_ckp = load_ckp
        
        self.frame_count=frame_count
        self.num_patches = num_patches
