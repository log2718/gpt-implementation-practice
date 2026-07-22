#script ported from jupyter notebook
import torch 
import torch.nn as nn 
from torch.nn import functional as F

#Hyperparameters ----
batch_size = 32 # to be processed in parallel
block_size = 128 # maximum context length
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
eval_iters = 100
n_embd = 192  #embedding dimension
n_head = 6
n_layer = 4
dropout = 0.2
# -------------------
torch.manual_seed(1337)

#read training text
from urllib.request import urlretrieve
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urlretrieve(url, "input.txt")
#Opening tiny shakespeare dataset
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

#characters in text
chars = sorted(list(set(text)))
vocab_size = len(chars) #65
#character level tokenizer
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
encode = lambda str: [stoi[char] for char in str]
decode = lambda int: ''.join([itos[i] for i in int])


#train val splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

#data loading
def get_batch(split):
    #generate small batch of data
    data = train_data if split == 'train' else val_data
    ix = torch.randint(0, len(data) - block_size, (batch_size,)) # generate batch size amount of random offsets

    # generate a row vector of data for each offset (for both context and target) and stack them in rows (4 x 8)
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device) 
    return x, y

#loss estimation function that is less noisy
@torch.no_grad()  # prevents calls to .backward to increase efficiency
def estimate_loss():
    out = {} 
    model.eval() 
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y) 
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


#one head of self-attention
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) #for creating lower triangular matrix

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape 
        k = self.key(x) #(B, T, C = head_size)
        q = self.query(x) #(B, T, C)
        #compute attention scores
        wei = q @ k.transpose(-2, -1) * self.head_size**-0.5 #normalization of weights variance
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) 
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        #weighted aggregation
        v = self.value(x) #(B, T, C)
        out = wei @ v #(B, T, C)
        return out

#multihead attention
class MultiHeadAttention(nn.Module):
    #Multiple heads of self attention in parallel

    def __init__(self, num_heads, head_size):
        super().__init__() 
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1) #concatenate along the channel dimensions
        out = self.proj(out) #recombine heads
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__() 
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),  #projection layer
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)
    
#Transformer block - communication (self attention) followed by computation (ffwd)
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__() 
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size) 
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        x = self.sa(self.ln1(x)) + x  #residual connections and layernorm (over the channel for each token)
        x = self.ffwd(self.ln2(x)) + x  
        return x    

#simple bigram model
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # lookup table for the next token's logits
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        #transformer blocks
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)  #language model head

    def forward(self, idx, targets=None):
        #both (B, T) tensor of integers
        B, T = idx.shape

        token_emb = self.token_embedding_table(idx) #(Batch, Time, Channel) = 4,8,n_embd
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) #(T, C=n_embd)
        x = token_emb + pos_emb #(B, T, C)
        x = self.blocks(x) #apply transformer blocks
        x = self.ln_f(x)
        logits = self.lm_head(x) #(B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            #pytorch expects the inputs to the cross entropy function to be batch, Channel, ...
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T) # or -1

            loss = F.cross_entropy(logits, targets)
            
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        #idx is (B, T) tensor
        for _ in range(max_new_tokens):
            #crop idx to block size
            idx_cond = idx[:, -block_size:]
            #get predictions
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :] #get last time step for the prediction, (B, C)
            probs = F.softmax(logits, dim=-1)  #(B, C)
            idx_next = torch.multinomial(probs, num_samples=1) #sample from dist, (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) #(B, T+1)

        return idx

model = BigramLanguageModel()
m = model.to(device)

#pytorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

#training
for iter in range(max_iters):

    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f'step{iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}')

    # sample a batch of data
    xb, yb = get_batch('train')

    #evaluate loss
    logits, loss = m(xb, yb) 
    optimizer.zero_grad(set_to_none=True) 
    loss.backward()
    optimizer.step()


#generate with the model
context = torch.zeros((1,1), dtype=torch.long, device=device) 
print(decode(m.generate(context, max_new_tokens=3000)[0].tolist())) 
