import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, ViTModel, ChineseCLIPModel


class SpatiotemporalConcealment(nn.Module):
    def __init__(self, num_patches=196, kernel_size=3):
        super().__init__()
        self.num_patches = num_patches
        self.temporal_conv = nn.Conv1d(
            in_channels=num_patches,
            out_channels=num_patches,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=num_patches,
            bias=True
        )

    def forward(self, patch_tensor, frame_feats, n_frames, padding_mask):
        B, T, N, D = patch_tensor.shape
        device = patch_tensor.device

        time_mask = torch.zeros(B, T - 1, dtype=torch.bool, device=device)
        for i in range(B):
            valid_len = n_frames[i].item()
            if valid_len > 1:
                time_mask[i, :valid_len - 1] = True

        delta_p = patch_tensor[:, 1:] - patch_tensor[:, :-1]
        r = torch.norm(delta_p, p=2, dim=-1)
        r = r.masked_fill(~time_mask.unsqueeze(-1), 0.0)
        r_perm = r.permute(0, 2, 1)

        r_conv = self.temporal_conv(r_perm)

        r_coherent = r_conv.permute(0, 2, 1)
        r_coherent = F.relu(r_coherent)
        r_coherent = r_coherent.masked_fill(~time_mask.unsqueeze(-1), 0.0)

        c, _ = torch.max(r_coherent, dim=-1)
        c_full = torch.zeros(B, T, device=device)

        for i in range(B):
            valid_len = n_frames[i].item()
            if valid_len > 1:
                c_full[i, 1:valid_len] = c[i, :valid_len - 1]

        c_full = c_full.masked_fill(padding_mask, float('-inf'))
        gamma = F.softmax(c_full, dim=-1)
        z_pat = torch.bmm(gamma.unsqueeze(1), frame_feats).squeeze(1)

        return z_pat


class AblationFusion(nn.Module):
    """
    Fusion ablation version aligned with four GIF characteristics:
      (1) Chinese Linguistic Opacity   -> multi-source text gating
      (2) Dynamic Expressiveness       -> z_dyn
      (3) Spatiotemporal Concealment   -> z_tra + z_pat
      (4) Cross-modal Interdependence  -> cross-modal adaptive gating
    config.ablation options:
      - 'none'           : no innovations (text sum + no vis branch + concat)
      - 'full'           : full model (text gates + 4 vis branches + modal gate)
      - 'text_only'      : only text enhancement (text gates + no vis + concat)
      - 'vis_only'       : only visual enhancement (text sum + 4 vis + concat)
      - 'fusion_only'    : only cross-modal fusion (text sum + no vis + modal gate)
      - 'text_no_gate1'  : remove gate1, keep gate2 (text_feat + gate2(meme))
      - 'text_no_gate2'  : remove gate2, keep gate1 (text_feat + gate1(text_desc))
      - 'text_only_text' : only text_feat, no gates, no desc (text_feat only)
      - 'vis_no_g'       : remove z_g (text sum + tra/dyn/pat + concat)
      - 'vis_no_tra'     : remove z_tra (text sum + g/dyn/pat + concat)
      - 'vis_no_dyn'     : remove z_dyn (text sum + g/tra/pat + concat)
      - 'vis_no_pat'     : remove z_pat (text sum + g/dyn/tra + concat)
      - 'vis_only_g'     : only z_g (text sum + g only + concat)
    """
    def __init__(self, config):
        super().__init__()
        self.device = config.device
        self.cv_path = config.vit_path
        self.nlp_path = config.roberta_path
        self.hidden_dim = config.hidden_dim
        self.top_k = getattr(config, 'top_k', 3)
        self.temporal_layers = getattr(config, 'temporal_layers', 2)
        self.ablation = getattr(config, 'ablation', 'full')
        self.cv_model = ViTModel.from_pretrained(self.cv_path)
        self.nlp_model = BertModel.from_pretrained(self.nlp_path)
        use_gate1 = self.ablation in ('full', 'text_only', 'text_no_gate2')
        use_gate2 = self.ablation in ('full', 'text_only', 'text_no_gate1')

        if use_gate1:
            self.text_gate_1 = nn.Linear(config.hidden_dim * 2, config.hidden_dim, bias=False)
        if use_gate2:
            self.text_gate_2 = nn.Linear(config.hidden_dim * 2, config.hidden_dim, bias=False)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=8,
            dim_feedforward=self.hidden_dim * 2,
            dropout=config.dropout_rnn,
            batch_first=True
        )

        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.temporal_layers)
        self.dropout_rnn = nn.Dropout(p=config.dropout_rnn)
        self.vis_branches = self._get_active_vis_branches()

        if 'g' in self.vis_branches:
            self.global_attn = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 1)
            )

        if 'tra' in self.vis_branches:
            self.transient_scorer = nn.Linear(self.hidden_dim, 1)

        if 'dyn' in self.vis_branches:
            self.dyn_mlp = nn.Sequential(
                nn.Linear(self.hidden_dim * 3, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout_rnn)
            )
            self.dyn_attn = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 1)
            )

        if 'pat' in self.vis_branches:
            num_patches = getattr(config, 'num_patches', 196)
            self.pat_module = SpatiotemporalConcealment(num_patches=num_patches, kernel_size=3)

        if len(self.vis_branches) > 0:
            self.visual_fusion = nn.Sequential(
                nn.Linear(self.hidden_dim * len(self.vis_branches), self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout_rnn)
            )

        use_modality_gate = self.ablation in ('full', 'fusion_only')

        if use_modality_gate:
            self.modality_gate = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1)
            )

        clf_input_dim = self.hidden_dim * 3 if use_modality_gate else self.hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(clf_input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_classifier),
            nn.Linear(self.hidden_dim, config.num_classes)
        )

    def _get_active_vis_branches(self):
        if self.ablation in ('full', 'vis_only'):
            return ['g', 'tra', 'dyn', 'pat']
        elif self.ablation in ('text_only','text_no_gate1','text_no_gate2','text_only_text'):
            return []
        elif self.ablation == 'vis_no_g':
            return ['tra', 'dyn', 'pat']
        elif self.ablation == 'vis_no_tra':
            return ['g', 'dyn', 'pat']
        elif self.ablation == 'vis_no_dyn':
            return ['g', 'tra', 'pat']
        elif self.ablation == 'vis_no_pat':
            return ['g', 'dyn', 'tra']
        elif self.ablation == 'vis_only_g':
            return ['g']
        else:
            return []


    def forward(self, **args):
        B = args['n_frames'].shape[0]

        text_outputs = self.nlp_model(
            input_ids=args['input_ids'].to(self.device),
            attention_mask=args['attention_mask'].to(self.device)
        )
        text_discription_outputs = self.nlp_model(
            input_ids=args['text_discription_input_ids'].to(self.device),
            attention_mask=args['text_discription_attention_mask'].to(self.device)
        )
        meme_discription_outputs = self.nlp_model(
            input_ids=args['meme_discription_input_ids'].to(self.device),
            attention_mask=args['meme_discription_attention_mask'].to(self.device)
        )
        
        text_feat = text_outputs['pooler_output']
        text_desc_feat = text_discription_outputs['pooler_output'] if text_discription_outputs is not None else torch.zeros_like(text_feat)
        meme_desc_feat = meme_discription_outputs['pooler_output'] if meme_discription_outputs is not None else torch.zeros_like(text_feat)

        if self.ablation in ('full', 'text_only'):
            attn_1 = torch.sigmoid(self.text_gate_1(torch.cat([text_feat, text_desc_feat], dim=-1)))
            attn_2 = torch.sigmoid(self.text_gate_2(torch.cat([text_feat, meme_desc_feat], dim=-1)))
            z_x = text_feat + attn_1 * text_desc_feat + attn_2 * meme_desc_feat
        elif self.ablation == 'text_no_gate1':
            attn_2 = torch.sigmoid(self.text_gate_2(torch.cat([text_feat, meme_desc_feat], dim=-1)))
            z_x = text_feat + attn_2 * meme_desc_feat
        elif self.ablation == 'text_no_gate2':
            attn_1 = torch.sigmoid(self.text_gate_1(torch.cat([text_feat, text_desc_feat], dim=-1)))
            z_x = text_feat + attn_1 * text_desc_feat
        elif self.ablation == 'text_only_text':
            z_x = text_feat
        else:
            z_x = text_feat + text_desc_feat + meme_desc_feat

        all_frames = args['all_frames'].to(self.device)
        n_frames = args['n_frames'].to(self.device)
        start_idx = args['start_idx'].to(self.device)

        vit_outputs = self.cv_model(pixel_values=all_frames)
        cnn_out = vit_outputs.pooler_output
        patch_feats = vit_outputs.last_hidden_state[:, 1:, :]

        seq_list = [cnn_out[s:s + l] for s, l in zip(start_idx, n_frames)]
        patch_seq_list = [patch_feats[s:s + l] for s, l in zip(start_idx, n_frames)]
        seq_tensor = torch.nn.utils.rnn.pad_sequence(seq_list, batch_first=True)
        patch_tensor = torch.nn.utils.rnn.pad_sequence(patch_seq_list, batch_first=True)
        max_T = seq_tensor.shape[1]
        padding_mask = torch.arange(max_T, device=self.device).unsqueeze(0) >= n_frames.unsqueeze(1)

        H = self.temporal_transformer(seq_tensor, src_key_padding_mask=padding_mask)
        H = self.dropout_rnn(H)

        if len(self.vis_branches) == 0:
            mask = (~padding_mask).unsqueeze(-1).float()
            z_v = (H * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            vis_feats = []
            if 'g' in self.vis_branches:
                attn_scores_g = self.global_attn(H).squeeze(-1)
                attn_scores_g = attn_scores_g.masked_fill(padding_mask, float('-inf'))
                attn_weights_g = F.softmax(attn_scores_g, dim=-1)
                z_g = torch.bmm(attn_weights_g.unsqueeze(1), H).squeeze(1)
                vis_feats.append(z_g)
            if 'tra' in self.vis_branches:
                s_t = self.transient_scorer(H).squeeze(-1)
                s_t = s_t.masked_fill(padding_mask, float('-inf'))
                z_tra_list = []
                for i in range(B):
                    valid_len = n_frames[i].item()
                    k = min(self.top_k, valid_len)
                    if k > 0:
                        topk_vals, topk_idx = torch.topk(s_t[i, :valid_len], k)
                        topk_weights = F.softmax(topk_vals, dim=-1)
                        h_topk = H[i, topk_idx, :]
                        z_tra_i = torch.sum(topk_weights.unsqueeze(-1) * h_topk, dim=0)
                    else:
                        z_tra_i = torch.zeros(self.hidden_dim, device=self.device)
                    z_tra_list.append(z_tra_i)
                z_tra = torch.stack(z_tra_list, dim=0)
                vis_feats.append(z_tra)
            if 'dyn' in self.vis_branches:
                z_dyn_list = []
                for i in range(B):
                    valid_len = n_frames[i].item()
                    if valid_len > 1:
                        h_valid = H[i, :valid_len, :]
                        h_t = h_valid[:-1]
                        h_t1 = h_valid[1:]
                        delta_h = h_t1 - h_t
                        d_t = self.dyn_mlp(torch.cat([h_t, h_t1, delta_h], dim=-1))
                        attn_scores_d = self.dyn_attn(d_t).squeeze(-1)
                        attn_weights_d = F.softmax(attn_scores_d, dim=-1)
                        z_dyn_i = torch.sum(attn_weights_d.unsqueeze(-1) * d_t, dim=0)
                    else:
                        z_dyn_i = torch.zeros(self.hidden_dim, device=self.device)
                    z_dyn_list.append(z_dyn_i)
                z_dyn = torch.stack(z_dyn_list, dim=0)
                vis_feats.append(z_dyn)
            if 'pat' in self.vis_branches:
                z_pat = self.pat_module(patch_tensor, H, n_frames, padding_mask)
                vis_feats.append(z_pat)
            z_v = self.visual_fusion(torch.cat(vis_feats, dim=-1))

        if self.ablation in ('full', 'fusion_only'):
            z_cat = torch.cat([z_v, z_x], dim=-1)
            gamma = torch.sigmoid(self.modality_gate(z_cat))
            z_f = gamma * z_v + (1 - gamma) * z_x
            final = torch.cat([z_f, z_v, z_x], dim=-1)
        else:
            final = torch.cat([z_v, z_x], dim=-1)

        logits = self.classifier(final)
        return logits


class AblationCLIP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.device = config.device
        self.path = config.clip_path
        self.hidden_dim = config.hidden_dim
        self.top_k = getattr(config, 'top_k', 3)
        self.temporal_layers = getattr(config, 'temporal_layers', 2)
        self.ablation = getattr(config, 'ablation', 'full')
        self.model = ChineseCLIPModel.from_pretrained(self.path)

        vision_dim = self.model.vision_model.config.hidden_size
        self.frame_proj = nn.Linear(vision_dim, self.hidden_dim)

        use_gate1 = self.ablation in ('full', 'text_only', 'text_no_gate2')
        use_gate2 = self.ablation in ('full', 'text_only', 'text_no_gate1')
        if use_gate1:
            self.text_gate_1 = nn.Linear(config.hidden_dim * 2, config.hidden_dim, bias=False)
        if use_gate2:
            self.text_gate_2 = nn.Linear(config.hidden_dim * 2, config.hidden_dim, bias=False)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=8,
            dim_feedforward=self.hidden_dim * 2,
            dropout=config.dropout_rnn,
            batch_first=True
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.temporal_layers)
        self.dropout_rnn = nn.Dropout(p=config.dropout_rnn)
        self.vis_branches = self._get_active_vis_branches()

        if 'g' in self.vis_branches:
            self.global_attn = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 1)
            )
        if 'tra' in self.vis_branches:
            self.transient_scorer = nn.Linear(self.hidden_dim, 1)
        if 'dyn' in self.vis_branches:
            self.dyn_mlp = nn.Sequential(
                nn.Linear(self.hidden_dim * 3, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout_rnn)
            )
            self.dyn_attn = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 1)
            )
        if 'pat' in self.vis_branches:
            num_patches = getattr(config, 'num_patches', 196)
            self.pat_module = SpatiotemporalConcealment(num_patches=num_patches, kernel_size=3)
        if len(self.vis_branches) > 0:
            self.visual_fusion = nn.Sequential(
                nn.Linear(self.hidden_dim * len(self.vis_branches), self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout_rnn)
            )

        use_modality_gate = self.ablation in ('full', 'fusion_only')
        if use_modality_gate:
            self.modality_gate = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1)
            )

        clf_input_dim = self.hidden_dim * 3 if use_modality_gate else self.hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(clf_input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_classifier),
            nn.Linear(self.hidden_dim, config.num_classes)
        )

    def _get_active_vis_branches(self):

        if self.ablation in ('full', 'vis_only'):
            return ['g', 'tra', 'dyn', 'pat']
        elif self.ablation in ('text_only','text_no_gate1','text_no_gate2','text_only_text'):
            return []
        elif self.ablation == 'vis_no_g':
            return ['tra', 'dyn', 'pat']
        elif self.ablation == 'vis_no_tra':
            return ['g', 'dyn', 'pat']
        elif self.ablation == 'vis_no_dyn':
            return ['g', 'tra', 'pat']
        elif self.ablation == 'vis_no_pat':
            return ['g', 'dyn', 'tra']
        elif self.ablation == 'vis_only_g':
            return ['g']
        else:
            return []


    def forward(self, **args):
        B = args['n_frames'].shape[0]

        text_features = self.model.get_text_features(
            input_ids=args['input_ids'].to(self.device),
            attention_mask=args['attention_mask'].to(self.device)
        )
        text_discription_features = self.model.get_text_features(
            input_ids=args['text_discription_input_ids'].to(self.device),
            attention_mask=args['text_discription_attention_mask'].to(self.device)
        )
        meme_discription_features = self.model.get_text_features(
            input_ids=args['meme_discription_input_ids'].to(self.device),
            attention_mask=args['meme_discription_attention_mask'].to(self.device)
        )

        text_feat = text_features
        text_desc_feat = text_discription_features if text_discription_features is not None else torch.zeros_like(text_feat)
        meme_desc_feat = meme_discription_features if meme_discription_features is not None else torch.zeros_like(text_feat)
        
        if self.ablation in ('full', 'text_only'):
            attn_1 = torch.sigmoid(self.text_gate_1(torch.cat([text_feat, text_desc_feat], dim=-1)))
            attn_2 = torch.sigmoid(self.text_gate_2(torch.cat([text_feat, meme_desc_feat], dim=-1)))
            z_x = text_feat + attn_1 * text_desc_feat + attn_2 * meme_desc_feat
        elif self.ablation == 'text_no_gate1':
            attn_2 = torch.sigmoid(self.text_gate_2(torch.cat([text_feat, meme_desc_feat], dim=-1)))
            z_x = text_feat + attn_2 * meme_desc_feat
        elif self.ablation == 'text_no_gate2':
            attn_1 = torch.sigmoid(self.text_gate_1(torch.cat([text_feat, text_desc_feat], dim=-1)))
            z_x = text_feat + attn_1 * text_desc_feat
        elif self.ablation == 'text_only_text':
            z_x = text_feat
        else:
            z_x = text_feat + text_desc_feat + meme_desc_feat

        all_frames = args['all_frames'].to(self.device)
        n_frames = args['n_frames'].to(self.device)
        start_idx = args['start_idx'].to(self.device)
        vision_outputs = self.model.vision_model(pixel_values=all_frames)
        cnn_out = self.frame_proj(vision_outputs.pooler_output)

        patch_feats = vision_outputs.last_hidden_state[:, 1:, :]
        seq_list = [cnn_out[s:s + l] for s, l in zip(start_idx, n_frames)]
        patch_seq_list = [patch_feats[s:s + l] for s, l in zip(start_idx, n_frames)]
        seq_tensor = torch.nn.utils.rnn.pad_sequence(seq_list, batch_first=True)
        patch_tensor = torch.nn.utils.rnn.pad_sequence(patch_seq_list, batch_first=True)
        max_T = seq_tensor.shape[1]
        padding_mask = torch.arange(max_T, device=self.device).unsqueeze(0) >= n_frames.unsqueeze(1)
        
        H = self.temporal_transformer(seq_tensor, src_key_padding_mask=padding_mask)
        H = self.dropout_rnn(H)

        if len(self.vis_branches) == 0:
            mask = (~padding_mask).unsqueeze(-1).float()
            z_v = (H * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            vis_feats = []
            if 'g' in self.vis_branches:
                attn_scores_g = self.global_attn(H).squeeze(-1)
                attn_scores_g = attn_scores_g.masked_fill(padding_mask, float('-inf'))
                attn_weights_g = F.softmax(attn_scores_g, dim=-1)
                z_g = torch.bmm(attn_weights_g.unsqueeze(1), H).squeeze(1)
                vis_feats.append(z_g)
            if 'tra' in self.vis_branches:
                s_t = self.transient_scorer(H).squeeze(-1)
                s_t = s_t.masked_fill(padding_mask, float('-inf'))
                z_tra_list = []
                for i in range(B):
                    valid_len = n_frames[i].item()
                    k = min(self.top_k, valid_len)
                    if k > 0:
                        topk_vals, topk_idx = torch.topk(s_t[i, :valid_len], k)
                        topk_weights = F.softmax(topk_vals, dim=-1)
                        h_topk = H[i, topk_idx, :]
                        z_tra_i = torch.sum(topk_weights.unsqueeze(-1) * h_topk, dim=0)
                    else:
                        z_tra_i = torch.zeros(self.hidden_dim, device=self.device)
                    z_tra_list.append(z_tra_i)
                z_tra = torch.stack(z_tra_list, dim=0)
                vis_feats.append(z_tra)
            if 'dyn' in self.vis_branches:
                z_dyn_list = []
                for i in range(B):
                    valid_len = n_frames[i].item()
                    if valid_len > 1:
                        h_valid = H[i, :valid_len, :]
                        h_t = h_valid[:-1]
                        h_t1 = h_valid[1:]
                        delta_h = h_t1 - h_t
                        d_t = self.dyn_mlp(torch.cat([h_t, h_t1, delta_h], dim=-1))
                        attn_scores_d = self.dyn_attn(d_t).squeeze(-1)
                        attn_weights_d = F.softmax(attn_scores_d, dim=-1)
                        z_dyn_i = torch.sum(attn_weights_d.unsqueeze(-1) * d_t, dim=0)
                    else:
                        z_dyn_i = torch.zeros(self.hidden_dim, device=self.device)
                    z_dyn_list.append(z_dyn_i)
                z_dyn = torch.stack(z_dyn_list, dim=0)
                vis_feats.append(z_dyn)
            if 'pat' in self.vis_branches:
                z_pat = self.pat_module(patch_tensor, H, n_frames, padding_mask)
                vis_feats.append(z_pat)
            z_v = self.visual_fusion(torch.cat(vis_feats, dim=-1))

        if self.ablation in ('full', 'fusion_only'):
            z_cat = torch.cat([z_v, z_x], dim=-1)
            gamma = torch.sigmoid(self.modality_gate(z_cat))
            z_f = gamma * z_v + (1 - gamma) * z_x
            final = torch.cat([z_f, z_v, z_x], dim=-1)
        else:
            final = torch.cat([z_v, z_x], dim=-1)

        logits = self.classifier(final)
        return logits
