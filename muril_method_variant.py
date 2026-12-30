import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

CATEGORY_LABELS = ["roads_transport", "water_supply", "electricity", "healthcare", "education",
                    "welfare_schemes", "law_and_order", "agriculture_irrigation"]
URGENCY_LABELS = ["routine", "high", "critical"]



class Config:
    seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_name = "google/muril-base-cased"
    max_len = 200    
    
    val_size = 0.15
    batch_size = 16
    epochs = 8
    patience = 4

    initial_unfrozen_layers = 4  
    unfreeze_step_per_epoch = 2   
    dropout = 0.2
    head_hidden = 256

    lr_encoder = 2e-5
    lr_heads = 1e-3
    weight_decay = 0.01
    warmup_ratio = 0.06
    grad_clip = 1.0

    w_category = 1.0
    w_urgency = 1.0
    use_class_weights = True
    critical_boost = 3.0


def config_to_dict(cfg: Config) -> dict:

    return {k: getattr(cfg, k) for k in dir(cfg)
            if not k.startswith("_") and not callable(getattr(cfg, k))}


def load_trained_model(checkpoint_path: str, tokenizer_dir: str, device: str = None):

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = Config()
    for k, v in ckpt["config"].items():
        setattr(cfg, k, v)
    cfg.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    cat_labels, urg_labels = ckpt["category_labels"], ckpt["urgency_labels"]
    model = MuRILMultiTask(cfg, len(cat_labels), len(urg_labels))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(cfg.device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    return model, tokenizer, cat_labels, urg_labels


class MuRILMultiTask(nn.Module):
    def __init__(self, cfg: Config, n_cat: int, n_urg: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(cfg.model_name, add_pooling_layer=False)
        H = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(cfg.dropout)
        self.head_cat = nn.Sequential(
            nn.Linear(H, cfg.head_hidden), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, n_cat),
        )
        self.head_urg = nn.Sequential(
            nn.Linear(H, cfg.head_hidden), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, n_urg),
        )

        self.n_encoder_layers = len(self.encoder.encoder.layer)
        self.freeze_encoder_embeddings()
        self.set_unfrozen_layers(cfg.initial_unfrozen_layers)

    def freeze_encoder_embeddings(self):
        for p in self.encoder.embeddings.parameters():
            p.requires_grad = False

    def set_unfrozen_layers(self, n_unfrozen: int):
        """Top-n_unfrozen encoder layers get requires_grad=True, the rest False.
        Called once at init, and again at the start of each epoch during
        gradual unfreezing."""
        n_unfrozen = min(n_unfrozen, self.n_encoder_layers)
        for i, layer in enumerate(self.encoder.encoder.layer):
            unfreeze = i >= (self.n_encoder_layers - n_unfrozen)
            for p in layer.parameters():
                p.requires_grad = unfreeze
        return n_unfrozen

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # [CLS] token representation
        cls = self.dropout(cls)
        return self.head_cat(cls), self.head_urg(cls)


# DATA
class GrievanceDataset(Dataset):

    def __init__(self, texts, y_cat, y_urg, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=False)
        self.y_cat = y_cat
        self.y_urg = y_urg

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {"input_ids": self.enc["input_ids"][i], "attention_mask": self.enc["attention_mask"][i]}
        if self.y_cat is not None:
            item["y_cat"] = int(self.y_cat[i])
            item["y_urg"] = int(self.y_urg[i])
        return item


def make_collate_fn(tokenizer, has_labels: bool):
    def collate(batch):
        padded = tokenizer.pad(
            {"input_ids": [b["input_ids"] for b in batch],
             "attention_mask": [b["attention_mask"] for b in batch]},
            padding=True, return_tensors="pt")
        out = {"input_ids": padded["input_ids"], "attention_mask": padded["attention_mask"]}
        if has_labels:
            out["y_cat"] = torch.tensor([b["y_cat"] for b in batch], dtype=torch.long)
            out["y_urg"] = torch.tensor([b["y_urg"] for b in batch], dtype=torch.long)
        return out
    return collate


def urgency_class_weights(y_urg_array, cfg: Config):
    n_urg = len(URGENCY_LABELS)
    counts = np.bincount(y_urg_array, minlength=n_urg).astype(float)
    counts[counts == 0] = 1.0
    inv = counts.sum() / (n_urg * counts)
    inv[URGENCY_LABELS.index("critical")] *= cfg.critical_boost
    return torch.tensor(inv, dtype=torch.float, device=cfg.device)


# TRAINING
def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_optimizer(model: MuRILMultiTask, cfg: Config):
    encoder_params = list(model.encoder.encoder.layer.parameters())
    head_params = list(model.head_cat.parameters()) + list(model.head_urg.parameters())
    return torch.optim.AdamW([
        {"params": encoder_params, "lr": cfg.lr_encoder},
        {"params": head_params, "lr": cfg.lr_heads},
    ], weight_decay=cfg.weight_decay)


def epoch_pass(model, loader, cfg: Config, loss_fn, opt=None, scheduler=None, trainable_params=None):
    training = opt is not None
    model.train() if training else model.eval()
    total_loss, ys_u, ps_u, ys_c, ps_c = 0.0, [], [], [], []
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for batch in loader:
            input_ids = batch["input_ids"].to(cfg.device)
            attention_mask = batch["attention_mask"].to(cfg.device)
            yc = batch["y_cat"].to(cfg.device)
            yu = batch["y_urg"].to(cfg.device)

            if training:
                opt.zero_grad()
            cat_logits, urg_logits = model(input_ids, attention_mask)
            loss = loss_fn(cat_logits, urg_logits, yc, yu)
            if training:
                loss.backward()
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                opt.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item()
            ys_u.extend(yu.cpu().numpy()); ps_u.extend(urg_logits.argmax(1).cpu().numpy())
            ys_c.extend(yc.cpu().numpy()); ps_c.extend(cat_logits.argmax(1).cpu().numpy())
    return (total_loss / max(len(loader), 1),
            np.array(ys_u), np.array(ps_u), np.array(ys_c), np.array(ps_c))


def train_and_predict(train_path: str, test_path: str, submission_path: str, cfg: Config = None):
    cfg = cfg or Config()
    set_seed(cfg.seed)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    train_df["text"] = (train_df["subject"].fillna("").astype(str) + " . " +
                         train_df["body"].fillna("").astype(str))
    test_df["text"] = (test_df["subject"].fillna("").astype(str) + " . " +
                        test_df["body"].fillna("").astype(str))

    cat2i = {c: i for i, c in enumerate(CATEGORY_LABELS)}
    urg2i = {u: i for i, u in enumerate(URGENCY_LABELS)}
    train_df["category"] = train_df["label"].str.split("|").str[0]
    train_df["urgency"] = train_df["label"].str.split("|").str[1]
    train_df["y_cat"] = train_df["category"].map(cat2i)
    train_df["y_urg"] = train_df["urgency"].map(urg2i)

    bad = train_df[train_df["y_cat"].isna() | train_df["y_urg"].isna()]
    if len(bad):
        raise ValueError(f"Labels not matching CATEGORY_LABELS/URGENCY_LABELS: "
                          f"{bad['label'].unique()[:5].tolist()}")

    tr_df, va_df = train_test_split(train_df, test_size=cfg.val_size, random_state=cfg.seed,
                                     stratify=train_df["label"])

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_ds = GrievanceDataset(tr_df["text"], tr_df["y_cat"].values, tr_df["y_urg"].values,
                                 tokenizer, cfg.max_len)
    val_ds = GrievanceDataset(va_df["text"], va_df["y_cat"].values, va_df["y_urg"].values,
                               tokenizer, cfg.max_len)
    collate_labeled = make_collate_fn(tokenizer, has_labels=True)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                           collate_fn=collate_labeled)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size * 2, collate_fn=collate_labeled)

    model = MuRILMultiTask(cfg, len(CATEGORY_LABELS), len(URGENCY_LABELS)).to(cfg.device)

    class_w = urgency_class_weights(tr_df["y_urg"].values, cfg)
    print(f"Urgency class weights ({URGENCY_LABELS}): {class_w.cpu().numpy().round(3).tolist()}")
    ce_cat = nn.CrossEntropyLoss()
    ce_urg = nn.CrossEntropyLoss(weight=class_w if cfg.use_class_weights else None)

    def total_loss(cat_logits, urg_logits, yc, yu):
        return cfg.w_category * ce_cat(cat_logits, yc) + cfg.w_urgency * ce_urg(urg_logits, yu)

    opt = build_optimizer(model, cfg)

    total_steps = len(train_dl) * cfg.epochs
    warmup_steps = int(cfg.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(opt, num_warmup_steps=warmup_steps,
                                                 num_training_steps=total_steps)
    print(f"LR schedule: {warmup_steps} warmup steps of {total_steps} total "
          f"(early stopping may end training before the schedule fully decays -- normal).")

    crit_idx = URGENCY_LABELS.index("critical")
    best_key, best_state, epochs_no_improve = (-1.0, -1.0, float("-inf")), None, 0

    for epoch in range(cfg.epochs):
        n_unfrozen = model.set_unfrozen_layers(
            cfg.initial_unfrozen_layers + cfg.unfreeze_step_per_epoch * epoch)
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        train_loss, _, _, _, _ = epoch_pass(model, train_dl, cfg, total_loss, opt,
                                             scheduler=scheduler, trainable_params=trainable_params)
        val_loss, va_y, va_p, va_yc, va_pc = epoch_pass(model, val_dl, cfg, total_loss)

        val_acc = accuracy_score(va_y, va_p)
        val_f1 = f1_score(va_y, va_p, average="macro", zero_division=0)
        val_crit_recall = recall_score(va_y, va_p, labels=[crit_idx], average="macro", zero_division=0)
        val_cat_acc = accuracy_score(va_yc, va_pc)

        print(f"Epoch {epoch + 1:2d} (unfrozen={n_unfrozen}/{model.n_encoder_layers}): "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"val_urg_acc={val_acc:.4f} val_urg_macroF1={val_f1:.4f} "
              f"val_crit_recall={val_crit_recall:.4f} val_cat_acc={val_cat_acc:.4f}")

        # tie-break with -val_loss: once crit_recall/macroF1 both hit their
        key = (val_crit_recall, val_f1, -val_loss)
        if key > best_key:
            best_key = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                print(f"Early stopping after {epoch + 1} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        checkpoint_path = submission_path.rsplit(".", 1)[0] + "_model.pt"
        torch.save({
            "model_state_dict": best_state,
            "config": config_to_dict(cfg),
            "category_labels": CATEGORY_LABELS,
            "urgency_labels": URGENCY_LABELS,
        }, checkpoint_path)

        tokenizer_dir = submission_path.rsplit(".", 1)[0] + "_tokenizer"
        tokenizer.save_pretrained(tokenizer_dir)

        print(f"Saved best checkpoint to {checkpoint_path} and tokenizer to {tokenizer_dir}/ "
              f"-- reload both with load_trained_model() for inference without retraining.")

    _, va_y, va_p, va_yc, va_pc = epoch_pass(model, val_dl, cfg, total_loss)
    print("\n=== Best checkpoint -- validation report ===")
    print(f"Urgency accuracy : {accuracy_score(va_y, va_p):.4f}")
    print(f"Urgency macro-F1 : {f1_score(va_y, va_p, average='macro', zero_division=0):.4f}")
    print(f"Critical recall  : {recall_score(va_y, va_p, labels=[crit_idx], average='macro', zero_division=0):.4f}")
    print(f"Category accuracy: {accuracy_score(va_yc, va_pc):.4f}")
    print(classification_report(va_y, va_p, target_names=URGENCY_LABELS, zero_division=0))

    test_ds = GrievanceDataset(test_df["text"], None, None, tokenizer, cfg.max_len)
    test_dl = DataLoader(test_ds, batch_size=cfg.batch_size * 2,
                          collate_fn=make_collate_fn(tokenizer, has_labels=False))

    model.eval()
    cat_preds, urg_preds = [], []
    with torch.no_grad():
        for batch in test_dl:
            input_ids = batch["input_ids"].to(cfg.device)
            attention_mask = batch["attention_mask"].to(cfg.device)
            cat_logits, urg_logits = model(input_ids, attention_mask)
            cat_preds.extend(cat_logits.argmax(1).cpu().numpy())
            urg_preds.extend(urg_logits.argmax(1).cpu().numpy())

    i2cat = {i: c for c, i in cat2i.items()}
    i2urg = {i: u for u, i in urg2i.items()}
    final_labels = [f"{i2cat[c]}|{i2urg[u]}" for c, u in zip(cat_preds, urg_preds)]
    submission = pd.DataFrame({"id": test_df["id"], "label": final_labels})
    submission.to_csv(submission_path, index=False)
    print(f"\nSaved submission to {submission_path}")
    print(submission.head())

    return model,tokenizer,cfg


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--train", type=str, default="/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/train.csv")
#     parser.add_argument("--test", type=str, default="/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/test.csv")
#     parser.add_argument("--out", type=str, default="submission_muril.csv")
#     parser.add_argument("--epochs", type=int, default=8)
#     parser.add_argument("--max-len", type=int, default=200)
#     parser.add_argument("--critical-boost", type=float, default=3.0)
#     args, _ = parser.parse_known_args()

#     cfg = Config()
#     cfg.epochs = args.epochs
#     cfg.max_len = args.max_len
#     cfg.critical_boost = args.critical_boost

#     train_and_predict(args.train, args.test, args.out, cfg=cfg)
train_and_predict("/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/train.csv", "/kaggle/input/competitions/constituency-war-room-grievance-triage-challenge/test.csv", "submission.csv", cv=False, local_val=True)