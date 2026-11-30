
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.readouts import build_readout
import transformers


class SmilesDataset(Dataset):
    def __init__(self, frame, targets):
        self.frame = frame.reset_index(drop=True)
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)
    
    def __getitem__(self, i):
        return {'smiles': str(self.frame.iloc[i].SMILES),
                'y': torch.tensor(self.y[i])}


class ChemBERTaModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = transformers.AutoTokenizer.from_pretrained( cfg.checkpoint, revision=cfg.revision)
        self.encoder = transformers.AutoModel.from_pretrained(  cfg.checkpoint, revision=cfg.revision, add_pooling_layer=False).to(device)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout( readout, self.encoder.config.hidden_size, n_targets).to(device)

    @property
    def device(self):
        return self.encoder.device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def collate(self, samples):
        smiles = [sample['smiles'] for sample in samples]
        tokens = self.tokenizer(smiles, padding=True, truncation=False, return_tensors='pt')
        labels = torch.stack([sample['y'] for sample in samples])
        return {'tokens': tokens, 'y': labels}

    def loader(self, frame, targets, batch_size, shuffle=False):
        return DataLoader(SmilesDataset(frame, targets), batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.collate, num_workers=0)

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

  
    def forward(self, batch):
        tokens = {name: value.to(self.device)
                  for name, value in batch['tokens'].items()}
        hidden = self.encoder(**tokens).last_hidden_state
        mask = tokens['attention_mask'].unsqueeze(-1).to(hidden.dtype)
        features = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.readout(features)
