import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from itertools import cycle
from tqdm import tqdm

from src.data.dataset import BanglishDataset
from src.data.unlabeled_dataset2 import UnlabeledDataset
from src.models.model import SentimentModel
from src.utils.metrics import compute_metrics
from src.utils.augmentations import weak_augment, strong_augment
from src.utils.tokenizer_helper import tokenize_batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(num_epochs=10, lambda_u=1.0, threshold=0.8, T=0.5):

    train_ds = BanglishDataset("data/processed/train.csv")
    val_ds = BanglishDataset("data/processed/val.csv")
    unlabeled_ds = UnlabeledDataset("data/raw/unlabeled_data.csv")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    unlabeled_loader = DataLoader(unlabeled_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16)

    model = SentimentModel().to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1 = 0.0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        loop = tqdm(zip(train_loader, cycle(unlabeled_loader)), total=len(train_loader))

        for l_batch, u_batch in loop:
            optimizer.zero_grad()

            # =========================
            # 🔹 Supervised Loss
            # =========================
            input_ids = l_batch["input_ids"].to(device)
            attention_mask = l_batch["attention_mask"].to(device)
            labels = l_batch["labels"].to(device)

            outputs = model(input_ids, attention_mask)
            sup_loss = loss_fn(outputs, labels)

            # =========================
            # 🔹 FixMatch Unlabeled
            # =========================

            # RAW TEXT
            weak_texts = [weak_augment(t) for t in u_batch]
            strong_texts = [strong_augment(t) for t in u_batch]

            weak_enc = tokenize_batch(weak_texts)
            strong_enc = tokenize_batch(strong_texts)

            weak_input_ids = weak_enc["input_ids"].to(device)
            weak_attention_mask = weak_enc["attention_mask"].to(device)

            strong_input_ids = strong_enc["input_ids"].to(device)
            strong_attention_mask = strong_enc["attention_mask"].to(device)

            # 🔹 Step 1: Weak prediction
            with torch.no_grad():
                weak_logits = model(weak_input_ids, weak_attention_mask)
                probs = torch.softmax(weak_logits, dim=1)

                # sharpening
                probs = probs ** (1 / T)
                probs = probs / probs.sum(dim=1, keepdim=True)

                max_probs, pseudo_labels = torch.max(probs, dim=1)
                mask = max_probs >= threshold

            # 🔹 Step 2: Strong prediction
            strong_logits = model(strong_input_ids, strong_attention_mask)

            # 🔹 Step 3: Unsupervised loss
            if mask.sum() > 0:
                unsup_loss = loss_fn(
                    strong_logits[mask],
                    pseudo_labels[mask]
                )
            else:
                unsup_loss = torch.tensor(0.0).to(device)

            # =========================
            # 🔹 Total Loss
            # =========================
            loss = sup_loss + lambda_u * unsup_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            loop.set_postfix(loss=loss.item())

        print(f"\nEpoch {epoch+1} Loss: {total_loss:.4f}")

        acc, f1 = evaluate(model, val_loader)

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "checkpoints/fixmatch_best.pt")
            print(f"Best FIxmatch model saved! F1: {best_f1:.4f}")

    return




def evaluate(model, loader):
    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask)
            pred = torch.argmax(outputs, dim=1)

            preds.extend(pred.cpu().numpy())
            labels.extend(y.cpu().numpy())

    acc, f1 = compute_metrics(preds, labels)
    print(f"Validation Accuracy: {acc:.4f}, F1: {f1:.4f}")
    return acc, f1