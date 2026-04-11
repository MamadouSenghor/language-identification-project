"""
Modèle mBERT (bert-base-multilingual-cased) pour l'identification de la langue.
Interface compatible avec NgramLanguageIdentifier : predict() et predict_proba().
"""

import os
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    BertTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)


# ---------------------------------------------------------------------------
# Dataset PyTorch
# ---------------------------------------------------------------------------


class LanguageDataset(Dataset):
    """Dataset PyTorch pour les paires (texte, label) de langue."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Modèle principal
# ---------------------------------------------------------------------------


class MBertLanguageIdentifier:
    """
    Identifieur de langue basé sur mBERT (bert-base-multilingual-cased).

    Interface compatible avec NgramLanguageIdentifier :
        model.predict(texts)      -> np.ndarray de strings
        model.predict_proba(texts)-> np.ndarray (n_texts, n_labels)
        model.train(texts, labels)-> alias de fit()

    Méthodes supplémentaires :
        model.fit(texts, labels, epochs, lr, X_val, y_val)
        model.save(save_dir)
        MBertLanguageIdentifier.load(save_dir)
    """

    MODEL_NAME = "bert-base-multilingual-cased"

    def __init__(
        self,
        num_labels=4,
        max_length=128,
        batch_size=32,
        device=None,
    ):
        self.num_labels = num_labels
        self.max_length = max_length
        self.batch_size = batch_size

        # Sélection automatique MPS (Apple Silicon) > CUDA > CPU
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.label2id = None  # str  -> int
        self.id2label = None  # int  -> str
        self.tokenizer = None
        self.model = None

    # ------------------------------------------------------------------
    # Méthodes internes
    # ------------------------------------------------------------------

    def _init_model(self):
        """Charge le tokenizer et le modèle mBERT depuis HuggingFace."""
        print(f"Chargement de {self.MODEL_NAME}...")
        self.tokenizer = BertTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = BertForSequenceClassification.from_pretrained(
            self.MODEL_NAME,
            num_labels=self.num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )
        self.model.to(self.device)

    def _encode_labels(self, labels):
        """Encode les labels string en entiers et construit les mappings."""
        unique_labels = sorted(set(labels))
        self.label2id = {label: i for i, label in enumerate(unique_labels)}
        self.id2label = {i: label for label, i in self.label2id.items()}
        return [self.label2id[l] for l in labels]

    def _make_dataloader(self, texts, labels=None, shuffle=False):
        """Crée un DataLoader PyTorch pour l'inférence ou l'entraînement."""
        if labels is None:
            labels = [0] * len(texts)
        dataset = LanguageDataset(texts, labels, self.tokenizer, self.max_length)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

    # ------------------------------------------------------------------
    # Entraînement
    # ------------------------------------------------------------------

    def fit(
        self,
        texts,
        labels,
        epochs=3,
        lr=2e-5,
        warmup_ratio=0.1,
        X_val=None,
        y_val=None,
        verbose=True,
    ):
        """
        Fine-tune mBERT sur le jeu d'entraînement.

        Args:
            texts       : list ou pd.Series de strings
            labels      : list ou pd.Series de codes de langues (str)
            epochs      : nombre d'époques
            lr          : learning rate (2e-5 recommandé pour BERT)
            warmup_ratio: proportion des steps pour le warmup linéaire
            X_val       : textes de validation (optionnel)
            y_val       : labels de validation (optionnel)
            verbose     : afficher la progression par step

        Returns:
            dict avec "train_loss", "train_accuracy", "val_accuracy"
        """
        texts = list(texts)
        labels_encoded = self._encode_labels(list(labels))

        self._init_model()
        train_loader = self._make_dataloader(texts, labels_encoded, shuffle=True)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=0.01,
            eps=1e-8,
        )

        total_steps = len(train_loader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        history = {"train_loss": [], "train_accuracy": [], "val_accuracy": []}

        print(f"\nDevice       : {self.device}")
        print(f"Labels       : {self.label2id}")
        print(f"Époques      : {epochs}")
        print(f"Batch size   : {self.batch_size}")
        print(f"Steps total  : {total_steps}  (warmup: {warmup_steps})")
        print("-" * 60)

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss, correct, total = 0.0, 0, 0

            for step, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                token_type_ids = batch["token_type_ids"].to(self.device)
                label_ids = batch["label"].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=label_ids,
                )
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                preds = outputs.logits.argmax(dim=-1)
                correct += (preds == label_ids).sum().item()
                total += len(label_ids)

                if verbose and (step + 1) % 10 == 0:
                    print(
                        f"  Époque {epoch} | Step {step+1:3d}/{len(train_loader)} "
                        f"| Loss: {total_loss / (step + 1):.4f}"
                    )

            epoch_loss = total_loss / len(train_loader)
            epoch_acc = correct / total
            history["train_loss"].append(epoch_loss)
            history["train_accuracy"].append(epoch_acc)

            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                val_acc = float(np.mean(np.array(val_preds) == np.array(list(y_val))))
                history["val_accuracy"].append(val_acc)
                print(
                    f"Époque {epoch}/{epochs} | Loss: {epoch_loss:.4f} | "
                    f"Train Acc: {epoch_acc:.4f} | Val Acc: {val_acc:.4f}"
                )
            else:
                print(
                    f"Époque {epoch}/{epochs} | Loss: {epoch_loss:.4f} | "
                    f"Train Acc: {epoch_acc:.4f}"
                )

        print("-" * 60)
        print("Entraînement terminé.")
        return history

    def train(self, texts, labels, **kwargs):
        """Alias de fit() — compatibilité avec NgramLanguageIdentifier."""
        return self.fit(texts, labels, **kwargs)

    # ------------------------------------------------------------------
    # Inférence
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(self, texts):
        """
        Prédit la langue pour une liste de textes.

        Args:
            texts: list ou pd.Series de strings

        Returns:
            np.ndarray de strings (codes ISO : 'fra', 'eng', 'spa', 'deu')
        """
        self.model.eval()
        texts = list(texts)
        loader = self._make_dataloader(texts, shuffle=False)

        all_preds = []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            token_type_ids = batch["token_type_ids"].to(self.device)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())

        return np.array([self.id2label[p] for p in all_preds])

    @torch.no_grad()
    def predict_proba(self, texts):
        """
        Retourne les probabilités de classe pour chaque texte.

        Returns:
            np.ndarray de shape (n_texts, n_labels)
        """
        self.model.eval()
        texts = list(texts)
        loader = self._make_dataloader(texts, shuffle=False)

        all_probs = []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            token_type_ids = batch["token_type_ids"].to(self.device)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

        return np.vstack(all_probs)

    # ------------------------------------------------------------------
    # Sauvegarde / Chargement
    # ------------------------------------------------------------------

    def save(self, save_dir):
        """
        Sauvegarde le modèle fine-tuné (poids + tokenizer + config labels).

        Args:
            save_dir: répertoire de destination (créé si inexistant)
        """
        os.makedirs(save_dir, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

        config = {
            "label2id": self.label2id,
            "id2label": {str(k): v for k, v in self.id2label.items()},
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "num_labels": self.num_labels,
        }
        config_path = os.path.join(save_dir, "mbert_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        print(f"Modèle sauvegardé dans : {save_dir}")

    @classmethod
    def load(cls, save_dir, device=None):
        """
        Charge un modèle fine-tuné depuis le disque.

        Args:
            save_dir: répertoire contenant le modèle sauvegardé
            device  : 'cuda', 'cpu' ou None (auto-détection)

        Returns:
            MBertLanguageIdentifier prêt à l'emploi
        """
        config_path = os.path.join(save_dir, "mbert_config.json")
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)

        instance = cls(
            num_labels=config["num_labels"],
            max_length=config["max_length"],
            batch_size=config["batch_size"],
            device=device,
        )
        instance.label2id = config["label2id"]
        instance.id2label = {int(k): v for k, v in config["id2label"].items()}

        instance.tokenizer = AutoTokenizer.from_pretrained(save_dir)
        instance.model = BertForSequenceClassification.from_pretrained(save_dir)
        instance.model.to(instance.device)
        instance.model.eval()

        print(f"Modèle chargé depuis : {save_dir}  (device: {instance.device})")
        return instance
