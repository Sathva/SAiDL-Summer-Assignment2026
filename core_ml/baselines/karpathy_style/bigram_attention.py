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


# --- HYPERPARAMETERS ---
batch_size    = 8
block_size    = 1024
max_iters     = 2500
eval_interval = 500
learning_rate = 3e-4
device        = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters    = 200
n_embd        = 384
n_head        = 6
n_layer       = 6
dropout       = 0.1
seed          = 1337
# -----------------------


# --- Load WikiText-2 ---
print("Loading WikiText-2 dataset...")
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
train_text = "\n".join(dataset['train']['text'])
val_text   = "\n".join(dataset['validation']['text'])


# --- Train BPE tokenizer ---
print("Training BPE tokenizer...")
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = ByteLevel()
trainer = BpeTrainer(vocab_size=8000, special_tokens=["[UNK]"])
tokenizer.train_from_iterator(dataset['train']['text'], trainer=trainer)
tokenizer.save("bpe_tokenizer.json")
tokenizer.decoder = decoders.ByteLevel()

vocab_size = tokenizer.get_vocab_size()
print(f"Vocab size: {vocab_size}")

encode = lambda s: tokenizer.encode(s).ids
decode = lambda l: tokenizer.decode(l)


# --- Encode dataset ---
print("Encoding dataset...")
train_data = torch.tensor(encode(train_text), dtype=torch.long)
val_data   = torch.tensor(encode(val_text),   dtype=torch.long)
print(f"Train tokens: {len(train_data)}, Val tokens: {len(val_data)}")
steps_per_epoch = max(1, len(train_data) // (batch_size * block_size))
print(f"Steps per epoch: {steps_per_epoch}")


# --- W&B init ---
wandb.init(
    project="gpt-wikitext2",
    group="part1_baseline",
    tags=["vanilla", "learned_pe", f"ctx{block_size}"],
    name=f"part1_baseline_seed{seed}",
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
        "seed":          seed,
    }
)


torch.manual_seed(seed)

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# --- POSITIONAL ENCODING (swappable) ---

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, block_size, n_embd):
        super().__init__()
        self.embedding = nn.Embedding(block_size, n_embd)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        return x + self.embedding(positions)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, block_size, n_embd):
        super().__init__()
        pe = torch.zeros(block_size, n_embd)
        position = torch.arange(0, block_size).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, n_embd, 2).float() * (-torch.log(torch.tensor(10000.0)) / n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


# --- ATTENTION (swappable) ---

class CausalSelfAttentionHead(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout_p = dropout

    def forward(self, x):
        k = self.key(x); q = self.query(x); v = self.value(x)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )


class MultiHeadAttention(nn.Module):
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


# --- FFN (swappable) ---

class FeedForward(nn.Module):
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


# --- BLOCK ---

class Block(nn.Module):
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


# --- MODEL ---

class TransformerLanguageModel(nn.Module):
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
        self.ln_f       = nn.LayerNorm(n_embd)
        self.lm_head    = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size

    def forward(self, idx, targets=None):
        tok_emb = self.token_embedding(idx)
        x = self.drop(self.pos_encoding(tok_emb))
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


model = TransformerLanguageModel(
    vocab_size    = vocab_size,
    n_embd        = n_embd,
    n_head        = n_head,
    n_layer       = n_layer,
    block_size    = block_size,
    dropout       = dropout,
    pos_enc_class = LearnedPositionalEncoding,
    head_class    = CausalSelfAttentionHead,
    ffn_class     = FeedForward,
).to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

if device == 'cuda':
    torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def estimate_loss():
    """Sampled eval used during training (fast)."""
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


@torch.no_grad()
def full_val_loss():
    """Deterministic full-pass val loss for final reporting."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, len(val_data) - block_size - 1, block_size):
        x = val_data[i : i + block_size].unsqueeze(0).to(device)
        y = val_data[i + 1 : i + block_size + 1].unsqueeze(0).to(device)
        _, loss = model(x, y)
        n = y.numel()
        total_loss += loss.item() * n
        total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


def get_peak_gpu_memory_mb():
    if device == 'cuda':
        return torch.cuda.max_memory_allocated() / 1024 ** 2
    return 0.0


optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
scaler    = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))


# --- TRAINING LOOP ---
print("Starting training...")
train_start_time = time.time()

# Throughput tracking: count only training tokens, time only training (not eval).
tokens_since_log = 0
train_time_since_log = 0.0
current_epoch    = -1
epoch_start_time = time.time()

for it in range(max_iters):

    if it % eval_interval == 0:
        throughput = tokens_since_log / train_time_since_log if train_time_since_log > 0 else 0
        losses = estimate_loss()
        val_perplexity   = torch.exp(torch.tensor(losses['val'])).item()
        train_perplexity = torch.exp(torch.tensor(losses['train'])).item()
        peak_memory_mb   = get_peak_gpu_memory_mb()

        print(
            f"step {it}: train {losses['train']:.4f} | val {losses['val']:.4f} | "
            f"val ppl {val_perplexity:.2f} | "
            f"{throughput:.0f} tok/s | peak {peak_memory_mb:.0f} MB"
        )
        wandb.log({
            "train/loss":                  losses['train'],
            "val/loss":                    losses['val'],
            "train/perplexity":            train_perplexity,
            "val/perplexity":              val_perplexity,
            "perf/throughput_tok_per_sec": throughput,
            "perf/peak_gpu_memory_mb":     peak_memory_mb,
            "step": it,
        })
        tokens_since_log = 0
        train_time_since_log = 0.0

    # Training step (timed for throughput).
    step_start = time.time()
    xb, yb = get_batch('train')
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == 'cuda')):
        logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if device == 'cuda':
        torch.cuda.synchronize()
    train_time_since_log += time.time() - step_start
    tokens_since_log     += batch_size * block_size

    epoch = it // steps_per_epoch
    if epoch != current_epoch:
        if current_epoch >= 0:
            epoch_time = time.time() - epoch_start_time
            print(f"  [Epoch {current_epoch} done in {epoch_time/60:.2f} min]")
            wandb.log({"perf/epoch_time_min": epoch_time / 60, "epoch": current_epoch, "step": it})
        current_epoch    = epoch
        epoch_start_time = time.time()

    wandb.log({"train/batch_loss": loss.item(), "step": it})


# --- FINAL METRICS (full val pass) ---
total_train_time = time.time() - train_start_time
final_val_loss   = full_val_loss()
final_val_ppl    = torch.exp(torch.tensor(final_val_loss)).item()
peak_memory_mb   = get_peak_gpu_memory_mb()

print(f"\nFinal step {max_iters}:")
print(f"  full val loss: {final_val_loss:.4f}")
print(f"  full val ppl:  {final_val_ppl:.2f}")
print(f"  peak GPU mem:  {peak_memory_mb:.0f} MB ({peak_memory_mb/1024:.2f} GB)")
print(f"  total train time: {total_train_time/60:.1f} min")

wandb.log({
    "val/final_loss":            final_val_loss,
    "val/final_perplexity":      final_val_ppl,
    "perf/peak_gpu_memory_mb":   peak_memory_mb,
    "perf/total_train_time_min": total_train_time / 60,
    "step": max_iters,
})


# --- CHECKPOINT ---
ckpt_path = f"checkpoint_{wandb.run.name}.pt"
torch.save({
    'model_state': model.state_dict(),
    'config': dict(
        vocab_size=vocab_size, n_embd=n_embd, n_head=n_head,
        n_layer=n_layer, block_size=block_size, dropout=dropout,
    ),
    'iter': max_iters,
    'final_val_loss': final_val_loss,
}, ckpt_path)
wandb.save(ckpt_path)
print(f"Saved checkpoint to {ckpt_path}")


# --- SAMPLE ---
context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)
sample_text = decode(generated[0].tolist())
print("\nGenerated sample:")
print(sample_text)

wandb.log({"generated_sample": wandb.Html(f"<pre>{sample_text}</pre>")})
wandb.finish()
