import argparse
import random
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

CATEGORY_LABELS = ["roads_transport", "water_supply", "electricity", "healthcare", "education",
                    "welfare_schemes", "law_and_order", "agriculture_irrigation"]
URGENCY_LABELS = ["routine", "high", "critical"]  

@dataclass
class Config:
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    token_level: str = "char"  
    max_vocab: int = 4000         
    min_freq: int = 2
    max_len: int = 300            
    lowercase: bool = True
    val_size: float = 0.12

    emb_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    bidirectional: bool = True
    attn_dim: int = 64
    dropout: float = 0.3
    pad_idx: int = 0
    head_hidden: int = 128

    # training
    batch_size: int = 32
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-5
    optimizer: str = "adamw"      # adamw | adam | sgd
    scheduler: str = "cosine"    # plateau | cosine | none
    grad_clip: float = 5.0
    patience: int = 8

    w_category: float = 1.0
    w_urgency: float = 1.0
    use_class_weights: bool = True
    critical_boost: float = 3.0


def tokenize(s: str, cfg: Config):
    s = s.lower() if cfg.lowercase else s
    return list(s) if cfg.token_level == "char" else s.split()


def build_vocab(texts, cfg: Config):
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t, cfg))
    itos = ["<PAD>", "<UNK>"] + [w for w, c in counter.most_common(cfg.max_vocab) if c >= cfg.min_freq]
    stoi = {w: i for i, w in enumerate(itos)}
    return itos, stoi


def encode(text: str, stoi: dict, cfg: Config):
    ids = [stoi.get(tok, 1) for tok in tokenize(text, cfg)][: cfg.max_len]  # 1 = <UNK>
    return ids + [0] * (cfg.max_len - len(ids))                             # 0 = <PAD>



class MultiLayerFCNN(nn.Module):

    def __init__(self, in_features, out_features, hidden=128, dropout_rate=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.fc_out = nn.Linear(hidden, out_features)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        return self.fc_out(x)


class Attention(nn.Module):

    def __init__(self, hidden_dim, attn_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, H, mask):
        e = self.v(torch.tanh(self.W(H))).squeeze(-1)
        e = e.masked_fill(mask == 0, -1e9)
        alpha = F.softmax(e, dim=1)
        context = torch.bmm(alpha.unsqueeze(1), H).squeeze(1)
        return context, alpha


class BiLSTMAttn(nn.Module):
    def __init__(self, cfg: Config, vocab_size, n_cat, n_urg):
        super().__init__()
        H = cfg.hidden_dim * (2 if cfg.bidirectional else 1)
        self.embedding = nn.Embedding(vocab_size, cfg.emb_dim, padding_idx=cfg.pad_idx)
        self.lstm = nn.LSTM(cfg.emb_dim, cfg.hidden_dim, num_layers=cfg.num_layers,
                             batch_first=True, bidirectional=cfg.bidirectional,
                             dropout=cfg.dropout if cfg.num_layers > 1 else 0.0)
        self.attn = Attention(H, cfg.attn_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.head_cat = MultiLayerFCNN(H, n_cat, hidden=cfg.head_hidden, dropout_rate=cfg.dropout)
        self.head_urg = MultiLayerFCNN(H, n_urg, hidden=cfg.head_hidden, dropout_rate=cfg.dropout)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.dropout(self.embedding(x))
        H, _ = self.lstm(emb)
        context, alpha = self.attn(H, mask)
        context = self.dropout(context)
        return self.head_cat(context), self.head_urg(context), alpha



class GrievanceDataset(Dataset):
    def __init__(self, frame):
        self.x = torch.tensor(np.stack(frame["x"].values), dtype=torch.long)
        self.yc = torch.tensor(frame["y_cat"].values, dtype=torch.long)
        self.yu = torch.tensor(frame["y_urg"].values, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.yc[i], self.yu[i]


class TestDataset(Dataset):

    def __init__(self, frame):
        self.x = torch.tensor(np.stack(frame["x"].values), dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def urgency_class_weights(train_df, cfg: Config):
    n_urg = len(URGENCY_LABELS)
    counts = train_df["y_urg"].value_counts().reindex(range(n_urg)).fillna(1).values.astype(float)
    inv = counts.sum() / (n_urg * counts)
    inv[URGENCY_LABELS.index("critical")] *= cfg.critical_boost
    return torch.tensor(inv, dtype=torch.float, device=cfg.device)


# TRAINING
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model, cfg: Config):
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)


def build_scheduler(opt, cfg: Config):
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    return None


def epoch_pass(model, loader, cfg: Config, loss_fn, opt=None):
    training = opt is not None
    model.train() if training else model.eval()
    total_loss, ys_u, ps_u, ys_c, ps_c = 0.0, [], [], [], []
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for x, yc, yu in loader:
            x, yc, yu = x.to(cfg.device), yc.to(cfg.device), yu.to(cfg.device)
            if training:
                opt.zero_grad()
            cat_logits, urg_logits, _ = model(x)
            loss = loss_fn(cat_logits, urg_logits, yc, yu)
            if training:
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
            total_loss += loss.item()
            ys_u.extend(yu.cpu().numpy())
            ps_u.extend(urg_logits.argmax(1).cpu().numpy())
            ys_c.extend(yc.cpu().numpy())
            ps_c.extend(cat_logits.argmax(1).cpu().numpy())
    return (total_loss / max(len(loader), 1),
            np.array(ys_u), np.array(ps_u), np.array(ys_c), np.array(ps_c))


def train_and_predict(train_path: str, test_path: str, submission_path: str, cfg: Config = None):
    cfg = cfg or Config()
    set_seed(cfg.seed)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    if "label" not in train_df.columns:
        raise ValueError("train.csv must contain a 'label' column.")

    train_df["text"] = (train_df["subject"].fillna("").astype(str) + " . " +
                         train_df["body"].fillna("").astype(str))
    test_df["text"] = (test_df["subject"].fillna("").astype(str) + " . " +
                        test_df["body"].fillna("").astype(str))

    train_df["category"] = train_df["label"].str.split("|").str[0]
    train_df["urgency"] = train_df["label"].str.split("|").str[1]

    itos, stoi = build_vocab(train_df["text"], cfg)
    print(f"Vocab size ({cfg.token_level}-level): {len(itos)}")

    cat2i = {c: i for i, c in enumerate(CATEGORY_LABELS)}
    urg2i = {u: i for i, u in enumerate(URGENCY_LABELS)}

    train_df["x"] = train_df["text"].apply(lambda t: encode(t, stoi, cfg))
    train_df["y_cat"] = train_df["category"].map(cat2i)
    train_df["y_urg"] = train_df["urgency"].map(urg2i)

    bad = train_df[train_df["y_cat"].isna() | train_df["y_urg"].isna()]
    if len(bad):
        raise ValueError(
            "Found labels that don't match CATEGORY_LABELS/URGENCY_LABELS at the top of this file "
            f"-- check spelling against the competition brief. Examples: {bad['label'].unique()[:5].tolist()}")
    train_df["y_cat"] = train_df["y_cat"].astype(int)
    train_df["y_urg"] = train_df["y_urg"].astype(int)

    tr_df, va_df = train_test_split(train_df, test_size=cfg.val_size, random_state=cfg.seed,
                                     stratify=train_df["label"])

    train_dl = DataLoader(GrievanceDataset(tr_df), batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(GrievanceDataset(va_df), batch_size=cfg.batch_size)

    model = BiLSTMAttn(cfg, len(itos), len(CATEGORY_LABELS), len(URGENCY_LABELS)).to(cfg.device)

    class_w = urgency_class_weights(tr_df, cfg)
    print(f"Urgency class weights ({URGENCY_LABELS}): {class_w.cpu().numpy().round(3).tolist()}")
    ce_cat = nn.CrossEntropyLoss()
    ce_urg = nn.CrossEntropyLoss(weight=class_w if cfg.use_class_weights else None)

    def total_loss(cat_logits, urg_logits, yc, yu):
        return cfg.w_category * ce_cat(cat_logits, yc) + cfg.w_urgency * ce_urg(urg_logits, yu)

    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)

    crit_idx = URGENCY_LABELS.index("critical")
    best_key, best_state, epochs_no_improve = (-1.0, -1.0), None, 0

    for epoch in range(1, cfg.epochs + 1):
        train_loss, tr_y, tr_p, tr_yc, tr_pc = epoch_pass(model, train_dl, cfg, total_loss, opt)
        val_loss, va_y, va_p, va_yc, va_pc = epoch_pass(model, val_dl, cfg, total_loss)

        val_acc = accuracy_score(va_y, va_p)
        val_f1 = f1_score(va_y, va_p, average="macro", zero_division=0)
        val_crit_recall = recall_score(va_y, va_p, labels=[crit_idx], average="macro", zero_division=0)
        val_cat_acc = accuracy_score(va_yc, va_pc)

        print(f"Epoch {epoch:2d}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_urg_acc={val_acc:.4f} val_urg_macroF1={val_f1:.4f} "
              f"val_crit_recall={val_crit_recall:.4f} val_cat_acc={val_cat_acc:.4f}")

        # checkpoint selection: critical-recall first, macro-F1 as tie-break
        key = (val_crit_recall, val_f1)
        if key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                print(f"Early stopping after {epoch} epochs "
                      f"(no critical-recall/macroF1 improvement for {cfg.patience}).")
                break

        if sched:
            sched.step(val_crit_recall) if cfg.scheduler == "plateau" else sched.step()

    if best_state is not None:
        model.load_state_dict(best_state)

    _, va_y, va_p, va_yc, va_pc = epoch_pass(model, val_dl, cfg, total_loss)
    print("\n=== Best checkpoint -- validation report ===")
    print(f"Urgency accuracy : {accuracy_score(va_y, va_p):.4f}")
    print(f"Urgency macro-F1 : {f1_score(va_y, va_p, average='macro', zero_division=0):.4f}")
    print(f"Critical recall  : {recall_score(va_y, va_p, labels=[crit_idx], average='macro', zero_division=0):.4f}")
    print(f"Category accuracy: {accuracy_score(va_yc, va_pc):.4f}")
    print("\nUrgency per-class report:")
    print(classification_report(va_y, va_p, target_names=URGENCY_LABELS, zero_division=0))

    test_df["x"] = test_df["text"].apply(lambda t: encode(t, stoi, cfg))
    test_dl = DataLoader(TestDataset(test_df), batch_size=cfg.batch_size)

    model.eval()
    cat_preds, urg_preds = [], []
    with torch.no_grad():
        for x in test_dl:
            x = x.to(cfg.device)
            cat_logits, urg_logits, _ = model(x)
            cat_preds.extend(cat_logits.argmax(1).cpu().numpy())
            urg_preds.extend(urg_logits.argmax(1).cpu().numpy())

    i2cat = {i: c for c, i in cat2i.items()}
    i2urg = {i: u for u, i in urg2i.items()}
    final_labels = [f"{i2cat[c]}|{i2urg[u]}" for c, u in zip(cat_preds, urg_preds)]

    submission = pd.DataFrame({"id": test_df["id"], "label": final_labels})
    submission.to_csv(submission_path, index=False)
    print(f"\nSaved submission to {submission_path}")
    print(submission.head())

    return model, itos, stoi, cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, default="/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/train.csv")
    parser.add_argument("--test", type=str, default="/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/test.csv")
    parser.add_argument("--out", type=str, default="submission_bilstm.csv")
    parser.add_argument("--token-level", type=str, default="char", choices=["char", "word"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--critical-boost", type=float, default=3.0)
    args, _ = parser.parse_known_args()

    cfg = Config(token_level=args.token_level, epochs=args.epochs, critical_boost=args.critical_boost)
    if args.max_len is not None:
        cfg.max_len = args.max_len
    elif args.token_level == "word":
        cfg.max_len = 60 

    train_and_predict(args.train, args.test, args.out, cfg=cfg)


##99.833