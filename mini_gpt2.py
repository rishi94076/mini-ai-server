import torch
import torch.nn as nn
import torch.nn.functional as F
import re
import os

# device
device = "cuda" if torch.cuda.is_available() else "cpu"

# hyperparameters
batch_size = 32
block_size = 128
max_iters = 20000
learning_rate = 1e-4
embedding_dim = 128
num_heads = 4
num_layers = 4

# load dataset
with open("clean_dialogues.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

# clean dataset
text = re.sub(r'[^a-z0-9 .,?!\n]', '', text)

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    data_src = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_src)-block_size, (batch_size,))
    x = torch.stack([data_src[i:i+block_size] for i in ix])
    y = torch.stack([data_src[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# transformer block
class TransformerBlock(nn.Module):
    def __init__(self, embed, heads):
        super().__init__()
        self.sa = nn.MultiheadAttention(embed, heads, batch_first=True)

        self.ff = nn.Sequential(
            nn.Linear(embed, embed*4),
            nn.ReLU(),
            nn.Linear(embed*4, embed)
        )

        self.ln1 = nn.LayerNorm(embed)
        self.ln2 = nn.LayerNorm(embed)

    def forward(self, x):
        attn,_ = self.sa(x,x,x)
        x = self.ln1(x+attn)

        ff = self.ff(x)
        x = self.ln2(x+ff)

        return x

# model
class MiniGPT(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_embedding = nn.Embedding(block_size, embedding_dim)

        self.blocks = nn.Sequential(
            *[TransformerBlock(embedding_dim,num_heads) for _ in range(num_layers)]
        )

        self.ln = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim,vocab_size)

    def forward(self,x,targets=None):

        B,T = x.shape

        tok = self.token_embedding(x)
        pos = self.pos_embedding(torch.arange(T,device=device))

        x = tok + pos

        x = self.blocks(x)
        x = self.ln(x)

        logits = self.head(x)

        loss=None
        if targets is not None:

            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)

            loss = F.cross_entropy(logits,targets)

        return logits,loss

    def generate(self, idx, max_new_tokens=120, temperature=0.8, top_k=20):

        self.eval()

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits,_ = self(idx_cond)

            logits = logits[:, -1, :] / temperature

            k = min(top_k, logits.size(-1))

            values, indices = torch.topk(logits, k)

            mask = torch.full_like(logits, float('-inf'))
            mask.scatter_(1, indices, values)

            probs = F.softmax(mask, dim=-1)

            next_idx = torch.multinomial(probs,1)

            idx = torch.cat((idx,next_idx),dim=1)

        self.train()

        return idx

model = MiniGPT().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# load model if exists
if os.path.exists("model.pth"):

    model.load_state_dict(torch.load("model.pth", map_location=device))
    print("Model loaded! Skipping training.")
    trained = True

else:

    print("Training new model...")
    trained = False

# training
if not trained:

    for step in range(max_iters):

        xb,yb = get_batch('train')

        logits,loss = model(xb,yb)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)

        optimizer.step()

        if step % 500 == 0:
            print("loss:",loss.item())

    print("Training finished")

    torch.save(model.state_dict(),"model.pth")

    print("Model saved!")

# chat loop
if __name__ == "__main__":

    print("\nMiniGPT Chat Ready (type 'exit' to quit)\n")

    while True:

        prompt = input("You: ")

        if prompt.lower() == "exit":
            break

        context = torch.tensor([encode(prompt)],dtype=torch.long).to(device)

        generated = model.generate(context,150)

        output = decode(generated[0].tolist())

        print("\nAI:",output,"\n")

    context = torch.tensor([encode(prompt)],dtype=torch.long).to(device)

    generated = model.generate(context,150)

    output = decode(generated[0].tolist())

    print("\nAI:",output,"\n")

