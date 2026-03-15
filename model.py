import torch
import torch.nn as nn
from torch.utils.data import Dataset

from transformers import AutoModel
from rdkit import Chem
import numpy as np

from utils import cal_prop

__all__ =  ["MolPropertyDataset", "MolCVAE"]

class MolPropertyDataset(Dataset):
    def __init__(self, dataset_path, tokenizer, max_length=120):
        """
        Args:
            dataset_path: Path to the .txt file containing SMILES.
            tokenizer: AutoTokenizer for ChemBERTa-3.
            max_length: Max sequence length for SMILES sequences[cite: 100].
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.smiles = []
        raw_props = []

        print(f"Loading and processing data from {dataset_path}...")

        # 1. Read file and calculate properties (cal_prop is pre-defined)
        with open(dataset_path, "r") as f:
            for line in f:
                smi = line.strip()
                if not smi:
                    continue

                # Using your pre-defined function: returns (mol, weight, logP, tpsa)
                mol, weight, logP, tpsa = cal_prop(smi)
                if mol is None:
                  continue

                # Only keep chemically valid molecules [cite: 104, 109]
                if mol is not None:
                    self.smiles.append(smi)
                    raw_props.append([weight, logP, tpsa])

        # 2. Vectorization and Normalization
        # The paper emphasizes normalizing properties to aid latent space convergence[cite: 90].
        property_matrix = np.array(raw_props, dtype=np.float32)
        self.props = self.normalize_properties(property_matrix)

        print(f"Successfully loaded {len(self.smiles)} valid molecules.")

    def normalize_properties(self, props):
        """Standardizes properties to mean 0 and std 1[cite: 90]."""
        means = props.mean(axis=0)
        stds = props.std(axis=0)
        # Handle cases with zero variance to prevent division by zero
        stds[stds == 0] = 1.0
        return (props - means) / stds

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        smi = self.smiles[idx]

        # 1. Prepare inputs for ChemBERTa-3 Encoder
        enc_dict = self.tokenizer(
            smi,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )

        # 2. Prepare Condition Vector (c) [cite: 68, 69]
        # This vector will be concatenated to the latent z in your model
        prop_vec = torch.tensor(self.props[idx], dtype=torch.float32)

        return {
            'input_ids': enc_dict['input_ids'].squeeze(0),
            'attention_mask': enc_dict['attention_mask'].squeeze(0),
            'properties': prop_vec,
            'labels': enc_dict['input_ids'].squeeze(0).clone(), # For VAE reconstruction loss [cite: 95]
            'raw_smiles': smi
        }
        
        
        


class MolCVAE(nn.Module):
    def __init__(self, model_name="DeepChem/ChemBERTa-77M-MLM", num_props=3, latent_dim=512, prop_emb_dim=128):
        super(MolCVAE, self).__init__()

        self.encoder_model = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.encoder_model.config.hidden_size

        # 2. VAE Bottleneck [cite: 66, 496]
        self.fc_mu = nn.Linear(self.hidden_size, latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_size, latent_dim)

        # 3. Property Embedding Network
        # This network transforms raw property values into a learned embedding vector
        self.prop_embedding_net = nn.Sequential(
            nn.Linear(num_props, 64),
            nn.ReLU(),
            nn.Linear(64, prop_emb_dim),
            nn.ReLU()
        )

        # 4. Decoder with Embedded Property Conditioning [cite: 68, 77]
        # Input is structural latent z + embedded property vector
        self.decoder_input_size = latent_dim + prop_emb_dim
        self.decoder_hidden_size = 512

        self.decoder_rnn = nn.GRU(
            input_size=self.decoder_input_size,
            hidden_size=self.decoder_hidden_size,
            num_layers=3,
            batch_first=True
        )

        self.fc_out = nn.Linear(self.decoder_hidden_size, 120)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, input_ids, attention_mask, properties):
        """
        input_ids: Tokens for ChemBERTa-3 encoder
        properties: Normalized property vector [cite: 90]
        """
        # --- Encoding ---
        outputs = self.encoder_model(input_ids=input_ids, attention_mask=attention_mask)
        # Use the CLS token as the aggregate structural representation
        pooler_output = outputs.last_hidden_state[:, 0, :]

        mu = self.fc_mu(pooler_output)
        logvar = self.fc_logvar(pooler_output)
        z = self.reparameterize(mu, logvar) # (B,512)

        # --- Property Embedding ---
        c_emb = self.prop_embedding_net(properties) # (B,128)

        z_cond = torch.cat([z, c_emb], dim=-1) # (B,640)

        # --- Decoding ---
        # Unroll for 120 time steps as per paper 
        seq_len = 120
        decoder_input = z_cond.unsqueeze(1).repeat(1, seq_len, 1) # (B,120,640)

        rnn_out, _ = self.decoder_rnn(decoder_input) # (B,120,512)
        logits = self.fc_out(rnn_out) # (B,120,120)

        return logits, mu, logvar