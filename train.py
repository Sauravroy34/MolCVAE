import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, random_split , Subset
from torch.optim import AdamW
import torch.nn.functional as F
from tqdm import tqdm

from model import MolPropertyDataset, MolCVAE
from utils import calculate_rl_reward



tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
print(tokenizer.vocab_size)
dataset = MolPropertyDataset(dataset_path = "smiles.txt",tokenizer = tokenizer)

if __name__ == "__main__":
    import sys
    sys.exit()


from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
# 1. Dataset Setup (85/15 Split)
train_size = int(0.85 * len(dataset))
val_size = len(dataset) - train_size


train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

model = MolCVAE()


optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
alpha = 0 # Scaling factor for RL loss
beta = 0.01  # Scaling factor for KL divergence [cite: 63]

def train_step(model, batch, device):
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    properties = batch['properties'].to(device) 
    labels = batch['labels'].to(device)

    # Forward pass
    logits, mu, logvar = model(input_ids, attention_mask, properties)


    recon_loss = F.cross_entropy(logits.view(-1, 120), labels.view(-1), ignore_index=tokenizer.pad_token_id)

    # B. KL Divergence Loss [cite: 63, 65]
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / input_ids.size(0)

    # C. RL Reward Loss (Policy Gradient) [cite: 51, 461]
    # Sample SMILES from the decoder output to get "actions"
    probs = F.softmax(logits, dim=-1)
    sampled_indices = torch.multinomial(probs.view(-1, 120), 1).view(input_ids.size(0), -1)

    # Decode sampled indices to SMILES for the RL Judge
    gen_smiles = tokenizer.batch_decode(sampled_indices, skip_special_tokens=True)
    print(gen_smiles[0])
    # Calculate rewards for the batch (using the calculate_rl_reward function defined earlier)
    # We pass the un-normalized target properties from the batch for comparison
    rewards = []
    for i, s in enumerate(gen_smiles):
        # We assume you have a way to access original un-normalized props for the judge
        r = calculate_rl_reward(s, batch['properties'][i])
        rewards.append(r)
    rewards = torch.tensor(rewards, device=device, dtype=torch.float32)

    # REINFORCE: -log_prob * Reward
    log_probs = torch.log(probs.gather(2, sampled_indices.unsqueeze(-1)).squeeze(-1))
    rl_loss = -(log_probs.sum(dim=1) * rewards).mean()

    # Total Loss
    total_loss = recon_loss + (beta * kl_loss) + (alpha * rl_loss)

    return total_loss, recon_loss, kl_loss, rl_loss

# 3. Main Loop
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

import os
from rdkit import Chem
from rdkit.Chem import Draw

output_base = "outputs"
os.makedirs(output_base, exist_ok=True)





num_epochs = 20 

for epoch in range(num_epochs):
    model.train()
    total_train_loss = 0

    # Training Loop
    for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
        optimizer.zero_grad()
        if epoch >= num_epochs/2:
            alpha = 0.01
        loss, r_loss, k_loss, rl_l = train_step(model, batch, device)
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()

    print(f"Epoch {epoch} | Train Loss: {total_train_loss / len(train_loader):.4f}")

    # --- Validation Check (Every 5 Epochs) ---
    if (epoch + 1) % 5 == 0:
        model.eval()
        # Create folder for this epoch
        epoch_dir = f"{output_base}/epoch_{epoch+1}"
        os.makedirs(epoch_dir, exist_ok=True)
        
        val_gen_smiles = []
        
        with torch.no_grad():
            # Run one validation batch for visualization
            val_batch = next(iter(val_loader))
            v_input_ids = val_batch['input_ids'].to(device)
            v_attn_mask = val_batch['attention_mask'].to(device)
            v_props = val_batch['properties'].to(device)
            
            # Forward pass [cite: 52, 60]
            v_logits, _, _ = model(v_input_ids, v_attn_mask, v_props)
            
            # Sample SMILES using stochastic write-out [cite: 105, 107]
            v_probs = F.softmax(v_logits, dim=-1)
            v_sampled = torch.multinomial(v_probs.view(-1, 120), 1).view(v_input_ids.size(0), -1)
            val_gen_smiles = tokenizer.batch_decode(v_sampled, skip_special_tokens=True)

        # --- Generate Images from SMILES using RDKit ---
        mols = []
        legends = []
        for i, smi in enumerate(val_gen_smiles[:8]): # Take first 8 for visualization
            mol = Chem.MolFromSmiles(smi)
            if mol:
                mols.append(mol)
                legends.append(f"Val_{i}")
        
        if mols:
            # Draw and save the image
            img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(300, 300), legends=legends)
            img.save(f"{epoch_dir}/generated_molecules.png")
            print(f"Validation images saved to {epoch_dir}")


# --- Final Model Save ---
torch.save(model.state_dict(), f"{output_base}/final_model.pt")
print("Training finished. Final model saved.")

