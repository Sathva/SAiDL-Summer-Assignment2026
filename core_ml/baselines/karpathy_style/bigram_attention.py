import torch
import time
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
import wandb
import os
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")


# --- THE FINAL HYPERPARAMETERS ---
batch_size    = 8
block_size    = 1024    
max_iters     = 5000
eval_interval = 500
learning_rate = 3e-4
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_embd        = 384
n_head        = 6
n_layer       = 6
dropout       = 0.2
# ---------------------------------


# --- HUGGINGFACE: Load WikiText-2 ---
print("Loading WikiText-2 dataset...")
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

train_text = "\n".join(dataset['train']['text'])
val_text   = "\n".join(dataset['validation']['text'])


# --- HUGGINGFACE: Train BPE Tokenizer ---
print("Training BPE tokenizer...")
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = ByteLevel()

trainer = BpeTrainer(
    vocab_size=8000,
    special_tokens=["[UNK]"]
)

tokenizer.train_from_iterator(
    dataset['train']['text'],
    trainer=trainer
)

tokenizer.save("bpe_tokenizer.json")
tokenizer.decoder = decoders.ByteLevel()
print("Tokenizer saved to bpe_tokenizer.json")

vocab_size = tokenizer.get_vocab_size()
print(f"Vocab size: {vocab_size}")

encode = lambda s: tokenizer.encode(s).ids
decode = lambda l: tokenizer.decode(l)


# --- HUGGINGFACE: Encode data into tensors ---
print("Encoding dataset...")
train_data = torch.tensor(encode(train_text), dtype=torch.long)
val_data   = torch.tensor(encode(val_text),   dtype=torch.long)
print(f"Train tokens: {len(train_data)}, Val tokens: {len(val_data)}")
steps_per_epoch = max(1, len(train_data) // (batch_size * block_size))
print(f"Steps per epoch: {steps_per_epoch}")


# --- WANDB: Initialise run ---
wandb.init(
    project="gpt-wikitext2",
    config={
        "batch_size":    batch_size,
        "block_size":    block_size,
        "max_iters":     max_iters,
        "learning_rate": learning_rate,
        "n_embd":        n_embd,
        "n_head":        n_head,
        "n_layer":       n_layer,
        "dropout":       dropout,
        "vocab_size":    vocab_size,
    }
)


torch.manual_seed(1337)

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


# ==============================================================================
# FIX 6: MODULAR COMPONENTS
# Each component (attention, positional encoding, FFN) is a standalone class.
# To swap attention type: pass a different attention class to Block().
# To swap positional encoding: pass a different pos_enc instance to the model.
# ==============================================================================


# --- POSITIONAL ENCODING (swappable) ---

class LearnedPositionalEncoding(nn.Module):
    """Standard learned positional embeddings (current baseline)."""
    def __init__(self, block_size, n_embd):
        super().__init__()
        self.embedding = nn.Embedding(block_size, n_embd)

    def forward(self, x):
        B, T, C = x.shape
        positions = torch.arange(T, device=x.device)  # (T,)
        return x + self.embedding(positions)           # (B, T, C)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding from 'Attention Is All You Need'."""
    def __init__(self, block_size, n_embd):
        super().__init__()
        pe = torch.zeros(block_size, n_embd)
        position = torch.arange(0, block_size).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, n_embd, 2).float() * (-torch.log(torch.tensor(10000.0)) / n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, T, C)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


# --- ATTENTION MECHANISMS (swappable) ---

class CausalSelfAttentionHead(nn.Module):
    """One head of standard causal self-attention."""
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout_p = dropout  # stored for scaled_dot_product_attention
        # block_size kept in signature for API compatibility with MultiHeadAttention

    def forward(self, x):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        return F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention.
    Pass a different head_class to swap the attention mechanism.
    e.g. MultiHeadAttention(n_head, head_size, head_class=SlidingWindowHead)
    """
    def __init__(self, n_embd, n_head, head_size, block_size, dropout,
                 head_class=CausalSelfAttentionHead, **head_kwargs):
        super().__init__()
        self.heads = nn.ModuleList([
            head_class(n_embd, head_size, block_size, dropout, **head_kwargs)
            for _ in range(n_head)
        ])
        self.proj    = nn.Linear(head_size * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


# --- FEED-FORWARD (swappable) ---

class FeedForward(nn.Module):
    """Standard FFN: Linear -> ReLU -> Linear."""
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


# --- TRANSFORMER BLOCK (swappable attention + ffn) ---

class Block(nn.Module):
    """
    One Transformer block.
    attn_module and ffn_module are passed in, making both swappable.
    """
    def __init__(self, n_embd, n_head, block_size, dropout,
                 head_class=CausalSelfAttentionHead,
                 ffn_class=FeedForward, **head_kwargs):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_embd, n_head, head_size, block_size,
                                       dropout, head_class=head_class, **head_kwargs)
        self.ffwd = ffn_class(n_embd, dropout)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# --- LANGUAGE MODEL ---

class TransformerLanguageModel(nn.Module):
    """
    Decoder-only Transformer language model.

    Swapping components:
      - Positional encoding: pass pos_enc_class=SinusoidalPositionalEncoding
      - Attention type:      pass head_class=<your attention head class>
      - FFN type:            pass ffn_class=<your FFN class>
    """
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout,
                 pos_enc_class=LearnedPositionalEncoding,
                 head_class=CausalSelfAttentionHead,
                 ffn_class=FeedForward, **head_kwargs):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.pos_encoding    = pos_enc_class(block_size, n_embd)
        self.drop            = nn.Dropout(dropout)
        self.blocks          = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout,
                  head_class=head_class, ffn_class=ffn_class, **head_kwargs)
            for _ in range(n_layer)
        ])
        self.ln_f    = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)       # (B, T, C)
        x = self.drop(self.pos_encoding(tok_emb)) # positional encoding applied here
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs  = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# --- INSTANTIATE BASELINE MODEL ---
# To use a different attention or positional encoding, change the class arguments here:
#   model = TransformerLanguageModel(..., pos_enc_class=SinusoidalPositionalEncoding)
#   model = TransformerLanguageModel(..., head_class=YourCustomHead)

model = TransformerLanguageModel(
    vocab_size   = vocab_size,
    n_embd       = n_embd,
    n_head       = n_head,
    n_layer      = n_layer,
    block_size   = block_size,
    dropout      = dropout,
    pos_enc_class = LearnedPositionalEncoding,   # swap here for Part 3
    head_class    = CausalSelfAttentionHead,     # swap here for Part 2
    ffn_class     = FeedForward,                 # swap here for Part 4
).to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

# Reset peak memory counter before training starts
if device == 'cuda':
    torch.cuda.reset_peak_memory_stats()


# --- LOSS + METRICS ESTIMATION ---

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_peak_gpu_memory_mb():
    """FIX 4: Returns peak GPU memory in MB since last reset."""
    if device == 'cuda':
        return torch.cuda.max_memory_allocated() / 1024 ** 2
    return 0.0


# --- OPTIMIZER + AMP ---
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scaler    = torch.amp.GradScaler(enabled=(device == 'cuda'))


# --- TRAINING LOOP ---
print("Starting training...")

# FIX 5: Track overall training start time
train_start_time = time.time()

# FIX 3: Throughput tracking
total_tokens_processed = 0
throughput_timer_start = time.time()

# Task 5: Epoch time tracking
current_epoch    = -1
epoch_start_time = time.time()

for iter in range(max_iters):

    if iter % eval_interval == 0:
        # FIX 5: Measure elapsed time for this interval
        interval_elapsed = time.time() - throughput_timer_start

        # FIX 3: Compute throughput over this interval
        tokens_this_interval = total_tokens_processed
        throughput = tokens_this_interval / interval_elapsed if interval_elapsed > 0 else 0

        losses = estimate_loss()

        # FIX 2: Compute validation perplexity
        val_perplexity   = torch.exp(torch.tensor(losses['val'])).item()
        train_perplexity = torch.exp(torch.tensor(losses['train'])).item()

        # FIX 4: Peak GPU memory
        peak_memory_mb = get_peak_gpu_memory_mb()

        print(
            f"step {iter}: "
            f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | "
            f"val ppl {val_perplexity:.2f} | "
            f"throughput {throughput:.0f} tok/s | "
            f"interval time {interval_elapsed:.1f}s | "
            f"peak mem {peak_memory_mb:.0f} MB"
        )

        wandb.log({
            "train/loss":                  losses['train'],
            "val/loss":                    losses['val'],
            "train/perplexity":            train_perplexity,
            "val/perplexity":              val_perplexity,
            "perf/throughput_tok_per_sec": throughput,
            "perf/interval_time_sec":      interval_elapsed,   # Task 5: time per interval
            "perf/peak_gpu_memory_mb":     peak_memory_mb,
            "step": iter,
        })

        # Reset throughput counters for next interval
        total_tokens_processed = 0
        throughput_timer_start = time.time()

    # Training step
    xb, yb = get_batch('train')
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == 'cuda')):
        logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    # FIX 3: Accumulate tokens processed (batch_size * block_size per step)
    total_tokens_processed += batch_size * block_size

    # Task 5: Detect epoch boundary and log epoch time
    epoch = iter // steps_per_epoch
    if epoch != current_epoch:
        if current_epoch >= 0:
            epoch_time = time.time() - epoch_start_time
            print(f"  [Epoch {current_epoch} completed in {epoch_time/60:.2f} min]")
            wandb.log({"perf/epoch_time_min": epoch_time / 60, "epoch": current_epoch, "step": iter})
        current_epoch    = epoch
        epoch_start_time = time.time()

    wandb.log({"train/batch_loss": loss.item(), "step": iter})


# --- FINAL METRICS ---
total_train_time = time.time() - train_start_time  # FIX 5

losses = estimate_loss()
val_perplexity   = torch.exp(torch.tensor(losses['val'])).item()
train_perplexity = torch.exp(torch.tensor(losses['train'])).item()
peak_memory_mb   = get_peak_gpu_memory_mb()

print(f"\nFinal step {max_iters}:")
print(f"  train loss:    {losses['train']:.4f}")
print(f"  val loss:      {losses['val']:.4f}")
print(f"  val perplexity: {val_perplexity:.2f}")
print(f"  peak GPU mem:   {peak_memory_mb:.0f} MB ({peak_memory_mb/1024:.2f} GB)")
print(f"  total train time: {total_train_time/60:.1f} min")

wandb.log({
    "train/loss":              losses['train'],
    "val/loss":                losses['val'],
    "train/perplexity":        train_perplexity,
    "val/perplexity":          val_perplexity,
    "perf/peak_gpu_memory_mb": peak_memory_mb,
    "perf/total_train_time_min": total_train_time / 60,
    "step": max_iters,
})


# --- GENERATE SAMPLE ---
context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)
sample_text = decode(generated[0].tolist())

print("\nGenerated sample:")
print(sample_text)

wandb.log({
    "generated_sample": wandb.Html(f"<pre>{sample_text}</pre>")
})

wandb.finish()
