import time
import torch
import pandas as pd
from datetime import timedelta
from PIL import Image, ImageSequence
from torch.utils.data import Dataset
from transformers import ChineseCLIPProcessor, AutoImageProcessor, BertTokenizer


class MemeDataset(Dataset):
    def __init__(self, config, json_path):
        self.config = config
        self.model_name = config.model_name
        self.tokenizer = BertTokenizer.from_pretrained(config.roberta_path)

        if self.model_name == "clip":
            self.processor = ChineseCLIPProcessor.from_pretrained(config.clip_path)
        elif self.model_name == "resnet":
            self.processor = AutoImageProcessor.from_pretrained(config.resnet_path)
        else:
            self.extractor = AutoImageProcessor.from_pretrained(config.vit_path)

        self.data = pd.read_json(json_path)
        self.max_len = config.pad_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        data_row = self.data.iloc[index]

        gif_name = data_row["gif_name"]
        text = data_row["embedded_text"]
        text_discription = data_row["text_desc"]
        meme_discription = data_row["visual_desc"]

        label = data_row["label_vector"]
        type_label = data_row["type_vector"]
        modal = data_row["modal_combine"]

        gif_path = self.config.meme_path + gif_name

        text = text if pd.notna(text) else ""
        text_discription = text_discription if pd.notna(text_discription) else ""
        meme_discription = meme_discription if pd.notna(meme_discription) else ""

        label = torch.tensor(label).float()
        type_label = torch.tensor(type_label).float()
        modal = torch.tensor(modal)

        im = Image.open(gif_path)
        frames = [f.convert('RGB') for f in ImageSequence.Iterator(im)]

        n = len(frames)
        if n > self.config.frame_count:
            indices = torch.linspace(0, n - 1, self.config.frame_count).long().tolist()
            frames = [frames[i] for i in indices]

        if self.model_name == "clip" or self.model_name == "resnet":
            pixel_list = [self.processor(images=frm, return_tensors='pt')['pixel_values'] for frm in frames]
            image_inputs = {'pixel_values': torch.cat(pixel_list, dim=0)}
        else:
            pv_list = [self.extractor(images=frm, return_tensors='pt')['pixel_values'] for frm in frames]
            image_inputs = {'pixel_values': torch.cat(pv_list, dim=0)}

        if self.model_name == "clip":
            text_inputs = self.processor(text, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")
            text_discription_inputs = self.processor(text_discription, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")
            meme_discription_inputs = self.processor(meme_discription, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")
        else:
            text_inputs = self.tokenizer(text, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")
            text_discription_inputs = self.tokenizer(text_discription, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")
            meme_discription_inputs = self.tokenizer(meme_discription, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")

        input_ids = text_inputs["input_ids"].squeeze()
        attention_mask = text_inputs["attention_mask"].squeeze()
        text_discription_input_ids = text_discription_inputs["input_ids"].squeeze()
        text_discription_attention_mask = text_discription_inputs["attention_mask"].squeeze()
        meme_discription_input_ids = meme_discription_inputs["input_ids"].squeeze()
        meme_discription_attention_mask = meme_discription_inputs["attention_mask"].squeeze()

        image_tensor = image_inputs["pixel_values"].squeeze()

        return dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            text_discription_input_ids=text_discription_input_ids,
            text_discription_attention_mask=text_discription_attention_mask,
            meme_discription_input_ids=meme_discription_input_ids,
            meme_discription_attention_mask=meme_discription_attention_mask,
            image_tensor=image_tensor,
            label=label,
            type_label=type_label,
            modal=modal,
            file_name=gif_name
        )


def get_time_dif(start_time):
    end_time = time.time()
    time_dif = end_time - start_time
    return timedelta(seconds=int(round(time_dif)))


def convert_onehot(config, label):
    onehot_label = [0 for i in range(config.num_classes)]
    onehot_label[int(label)] = 1
    return onehot_label


def mem_collate_fn(batch):
    for item in batch:
        img = item['image_tensor']
        if img.dim() == 3:
            item['image_tensor'] = img.unsqueeze(0)
        elif img.dim() != 4:
            raise ValueError(
                f"Unexpected image tensor dim: {img.dim()}, "
                f"shape: {img.shape}, gif file: {item.get('file_name', 'unknown')}"
            )

    batch = sorted(batch, key=lambda x: x['image_tensor'].shape[0], reverse=True)
    n_frames = torch.tensor([item['image_tensor'].shape[0] for item in batch])
    max_frames = n_frames.max().item()

    start_idx = torch.zeros(len(batch), dtype=torch.long)
    start_idx[1:] = torch.cumsum(n_frames, dim=0)[:-1]

    all_frames = torch.cat([item['image_tensor'] for item in batch], dim=0)

    keys = batch[0].keys()
    out = {
        'all_frames': all_frames,
        'n_frames': n_frames,
        'start_idx': start_idx,
        'max_frames': max_frames
    }

    for k in keys:
        if k == 'image_tensor':
            continue
        lst = [item[k] for item in batch]
        if any(x is None for x in lst):
            out[k] = lst
            continue
        if isinstance(lst[0], torch.Tensor) and lst[0].dim() == 0:
            out[k] = torch.stack(lst)
        elif isinstance(lst[0], torch.Tensor):
            out[k] = torch.nn.utils.rnn.pad_sequence(lst, batch_first=True)
        else:
            out[k] = lst
    return out
