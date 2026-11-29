"""AI Detector Training Suite (CPU Feature-Fusion Student + GPU Transformer Encoder).

Implements two reproducible paths:
1) --mode cpu_student (Runs locally on CPU today):
   Trains a custom 2-layer MLP (16 -> 32 -> 3 classes: Human, AI, Mixed) +
   stop-gradient auxiliary AIR probe over DistilGPT-2 ONNX predictability &
   stylometric signals with CutOut feature masking, then calibrates Length-Aware
   MCP thresholds (target FPR <= 1%) and exports models/detector/ + models/calibration/.
2) --mode gpu_transformer (Google Colab T4 / CUDA GPU):
   Fine-tunes DeBERTa-v3 / ModernBERT with CutOut token masking, CustomAIDetectorHead
   stop-gradient AIR probe, conformal calibration, and INT8 ONNX export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from training.calibration.conformal import ConformalMCPCalibrator
from training.ai_detector.features import FEATURE_NAMES, extract_detector_features

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:  # CPU-only ONNX inference/student environment
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


if _TORCH_AVAILABLE:
    class CustomAIDetectorHead(nn.Module):
        """Custom classification head with stop-gradient auxiliary AIR probe."""

        def __init__(self, hidden_dim: int = 768, num_classes: int = 3):
            super().__init__()
            # Primary 2-layer MLP classifier head
            self.primary_mlp = nn.Sequential(
                nn.Linear(hidden_dim, 512),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(512, num_classes),
            )
            # Auxiliary AIR AI-paraphrase probe head with stop-gradient
            self.air_probe_head = nn.Sequential(
                nn.Linear(hidden_dim, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, 1),
                nn.Sigmoid(),
            )

        def forward(self, pooled_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # Primary logits [batch, 3]
            primary_logits = self.primary_mlp(pooled_features)

            # Stop-gradient to ensure auxiliary probe never shifts the shared representation
            detached_features = pooled_features.detach()
            air_score = self.air_probe_head(detached_features)

            return primary_logits, air_score


    def apply_cutout_masking(
        input_ids: torch.Tensor,
        mask_token_id: int,
        prob: float = 0.5,
        min_mask_ratio: float = 0.15,
        max_mask_ratio: float = 0.75,
    ) -> torch.Tensor:
        """Random token CutOut masking to prevent surface-cliché overfitting."""
        if random.random() > prob:
            return input_ids

        masked_ids = input_ids.clone()
        batch_size, seq_len = input_ids.shape

        for b in range(batch_size):
            mask_ratio = random.uniform(min_mask_ratio, max_mask_ratio)
            num_to_mask = int(seq_len * mask_ratio)
            if num_to_mask > 0:
                indices = random.sample(range(seq_len), num_to_mask)
                masked_ids[b, indices] = mask_token_id

        return masked_ids


    def train_step(
        model: nn.Module,
        head: CustomAIDetectorHead,
        batch_inputs: torch.Tensor,
        labels: torch.Tensor,
        air_labels: Optional[torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> float:
        optimizer.zero_grad()
        # Forward pass
        pooled = model(batch_inputs) if callable(model) else batch_inputs
        logits, air_scores = head(pooled)

        loss_primary = F.cross_entropy(logits, labels)
        loss = loss_primary

        if air_labels is not None:
            loss_air = F.binary_cross_entropy(air_scores.squeeze(-1), air_labels)
            loss = loss + 0.5 * loss_air

        loss.backward()
        optimizer.step()
        return loss.item()


class CustomStudentMLPTrainer:
    """CPU-runnable NumPy trainer for the custom 3-class + stop-grad AIR classifier."""

    def __init__(self, in_dim: int = len(FEATURE_NAMES), hidden_dim: int = 32, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((in_dim, hidden_dim)) * math.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_dim, 3)) * math.sqrt(2.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(3, dtype=np.float32)
        # Decoupled auxiliary AIR probe head (trained with stopped gradients into W1/b1)
        self.W_air = (rng.standard_normal((hidden_dim, 1)) * 0.05).astype(np.float32)
        self.b_air = np.zeros(1, dtype=np.float32)
        self.feat_mean = np.zeros(in_dim, dtype=np.float32)
        self.feat_std = np.ones(in_dim, dtype=np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))

    def predict_probs(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xn = (X - self.feat_mean) / np.where(self.feat_std < 1e-6, 1.0, self.feat_std)
        h = np.maximum(0.0, Xn @ self.W1 + self.b1)
        probs = self._softmax(h @ self.W2 + self.b2)
        air_probs = self._sigmoid(h @ self.W_air + self.b_air).squeeze(-1)
        return probs, air_probs

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        air_y: np.ndarray,
        epochs: int = 240,
        lr: float = 0.03,
        weight_decay: float = 1e-3,
        cutout_prob: float = 0.35,
        seed: int = 42,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        self.feat_mean = np.mean(X, axis=0).astype(np.float32)
        self.feat_std = np.std(X, axis=0).astype(np.float32)
        denom = np.where(self.feat_std < 1e-6, 1.0, self.feat_std)
        Xn_clean = ((X - self.feat_mean) / denom).astype(np.float32)

        N = X.shape[0]
        y_onehot = np.eye(3, dtype=np.float32)[y]
        # Asymmetric human-safety class weight: extra penalty on misclassifying Human (0) as AI (1/2)
        sample_weights = np.where(y == 0, 1.35, 1.0).astype(np.float32)[:, None]

        # Adam state
        params = [self.W1, self.b1, self.W2, self.b2, self.W_air, self.b_air]
        m_states = [np.zeros_like(p) for p in params]
        v_states = [np.zeros_like(p) for p in params]

        final_loss = 0.0
        for epoch in range(1, epochs + 1):
            # Apply CutOut masking randomly to stylometric subset features [5:11]
            Xn = Xn_clean.copy()
            if cutout_prob > 0:
                drop_mask = rng.random((N, 6)) < cutout_prob
                Xn[:, 5:11] = np.where(drop_mask, 0.0, Xn[:, 5:11])

            # Forward pass
            z1 = Xn @ self.W1 + self.b1
            h = np.maximum(0.0, z1)
            logits = h @ self.W2 + self.b2
            probs = self._softmax(logits)

            # Weighted cross-entropy loss
            loss_ce = -np.sum(sample_weights * y_onehot * np.log(np.clip(probs, 1e-7, 1.0))) / N
            dlogits = (probs - y_onehot) * sample_weights / N

            dW2 = h.T @ dlogits + weight_decay * self.W2
            db2 = np.sum(dlogits, axis=0)
            dh = dlogits @ self.W2.T
            dz1 = dh * (z1 > 0).astype(np.float32)
            dW1 = Xn.T @ dz1 + weight_decay * self.W1
            db1 = np.sum(dz1, axis=0)

            # Stop-gradient AIR auxiliary head (only updates W_air, b_air; never shifts W1/b1!)
            h_detached = h.copy()
            air_pred = self._sigmoid(h_detached @ self.W_air + self.b_air)
            air_target = air_y[:, None].astype(np.float32)
            d_air_logit = (air_pred - air_target) / N
            dW_air = h_detached.T @ d_air_logit + weight_decay * self.W_air
            db_air = np.sum(d_air_logit, axis=0)

            grads = [dW1, db1, dW2, db2, dW_air, db_air]
            cos_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * epoch / epochs)))

            for idx, (p, g) in enumerate(zip(params, grads)):
                m_states[idx] = 0.9 * m_states[idx] + 0.1 * g
                v_states[idx] = 0.999 * v_states[idx] + 0.001 * (g * g)
                m_hat = m_states[idx] / (1.0 - 0.9**epoch)
                v_hat = v_states[idx] / (1.0 - 0.999**epoch)
                p -= (cos_lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

            final_loss = float(loss_ce)

        preds = np.argmax(self.predict_probs(X)[0], axis=-1)
        acc = float(np.mean(preds == y))
        return {"train_loss": round(final_loss, 4), "train_acc": round(acc, 4)}

    def save(self, model_dir: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            model_dir / "custom_detector_head.npz",
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W_air=self.W_air,
            b_air=self.b_air,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
        )
        meta_payload = {
            "architecture": "CustomStudentMLP+AIR-StopGrad",
            "feature_names": FEATURE_NAMES,
            "classes": ["Human", "AI", "Mixed"],
            **(metadata or {}),
        }
        (model_dir / "head_metadata.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_cpu_student_training() -> Dict[str, Any]:
    """Builds/loads dataset, extracts ONNX+stylometric features, trains MLP+AIR, fits MCP calibration."""
    from training.ai_detector.build_dataset import build_splits
    from services.custom_inference.neural_detector import NeuralHybridAIDetector

    data_dir = _PROJECT_ROOT / "data"
    if not (data_dir / "detector_train.jsonl").is_file():
        build_splits(out_dir=data_dir)

    train_rows = _load_jsonl(data_dir / "detector_train.jsonl")
    val_rows = _load_jsonl(data_dir / "detector_val.jsonl")
    esl_rows = _load_jsonl(data_dir / "detector_esl_val.jsonl")

    onnx_helper = NeuralHybridAIDetector()
    onnx_cache: Dict[str, Optional[Dict[str, float]]] = {}

    def _featurize(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        feats, labels, airs = [], [], []
        for r in rows:
            txt = r["text"]
            if txt not in onnx_cache:
                onnx_cache[txt] = onnx_helper.compute_neural_stats(txt) if onnx_helper.neural_ready else None
            feats.append(extract_detector_features(txt, onnx_cache[txt]))
            labels.append(int(r["label"]))
            airs.append(float(r.get("air_label", 0.0)))
        return np.stack(feats), np.asarray(labels, dtype=np.int64), np.asarray(airs, dtype=np.float32)

    X_train, y_train, air_train = _featurize(train_rows)
    X_val, y_val, _ = _featurize(val_rows)
    X_esl, _, _ = _featurize(esl_rows)

    trainer = CustomStudentMLPTrainer()
    train_metrics = trainer.fit(X_train, y_train, air_train)

    val_probs, _ = trainer.predict_probs(X_val)
    val_preds = np.argmax(val_probs, axis=-1)
    # AI probability = P(AI) + P(Mixed)
    val_ai_raw = np.clip(val_probs[:, 1] + 0.85 * val_probs[:, 2], 0.0, 1.0)

    # Fit Length-Aware Conformal Prediction strictly on Human + ESL validation split (target FPR <= 1%)
    esl_probs, _ = trainer.predict_probs(X_esl)
    esl_ai_raw = np.clip(esl_probs[:, 1] + 0.85 * esl_probs[:, 2], 0.0, 1.0)
    esl_lengths = [int(r.get("word_count", len(r["text"].split()))) for r in esl_rows]

    calibrator = ConformalMCPCalibrator(target_fpr=0.01)
    calibrator.fit(esl_ai_raw.tolist(), esl_lengths)

    human_mask = y_val == 0
    ai_mask = y_val != 0
    human_fpr = float(np.mean([
        calibrator.calibrate(float(s), int(r.get("word_count", 50)))[0] >= 0.20
        for s, r in zip(val_ai_raw[human_mask], [r for r in val_rows if r["label"] == 0])
    ])) if np.any(human_mask) else 0.0
    ai_tpr = float(np.mean([
        calibrator.calibrate(float(s), int(r.get("word_count", 50)))[0] >= 0.20
        for s, r in zip(val_ai_raw[ai_mask], [r for r in val_rows if r["label"] != 0])
    ])) if np.any(ai_mask) else 0.0

    eval_report = {
        "mode": "cpu_student",
        "onnx_backbone": onnx_helper.model_name,
        "train_samples": int(len(train_rows)),
        "val_samples": int(len(val_rows)),
        "esl_calibration_samples": int(len(esl_rows)),
        "val_accuracy": round(float(np.mean(val_preds == y_val)), 4),
        "val_human_esl_fpr": round(human_fpr, 4),
        "val_multi_llm_tpr": round(ai_tpr, 4),
        **train_metrics,
    }

    trainer.save(_PROJECT_ROOT / "models" / "detector", metadata=eval_report)
    calibrator.save(str(_PROJECT_ROOT / "models" / "calibration" / "conformal_curves.json"), extra_metadata=eval_report)
    (_PROJECT_ROOT / "models" / "calibration" / "eval_report.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )
    return eval_report


def run_gpu_transformer_training(
    base_model: str = "microsoft/deberta-v3-small",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 2e-5,
) -> Dict[str, Any]:
    """GPU Transformer Trainer (for Colab T4 / Kaggle): Fine-tunes DeBERTa/ModernBERT + ONNX INT8 export."""
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch + transformers required for --mode gpu_transformer. Use Google Colab T4 or run --mode cpu_student locally.")

    from transformers import AutoModel, AutoTokenizer
    from training.ai_detector.build_dataset import build_splits
    from training.export.export_onnx_trt import quantize_onnx_int8

    data_dir = _PROJECT_ROOT / "data"
    if not (data_dir / "detector_train.jsonl").is_file():
        build_splits(out_dir=data_dir)

    train_rows = _load_jsonl(data_dir / "detector_train.jsonl")
    esl_rows = _load_jsonl(data_dir / "detector_esl_val.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    backbone = AutoModel.from_pretrained(base_model).to(device)
    head = CustomAIDetectorHead(hidden_dim=backbone.config.hidden_size, num_classes=3).to(device)

    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(head.parameters()),
        lr=lr,
        weight_decay=0.01,
    )
    mask_id = tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 0

    backbone.train()
    head.train()
    for epoch in range(epochs):
        random.shuffle(train_rows)
        total_loss = 0.0
        for i in range(0, len(train_rows), batch_size):
            batch = train_rows[i : i + batch_size]
            enc = tokenizer(
                [r["text"] for r in batch],
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)
            masked_ids = apply_cutout_masking(enc["input_ids"], mask_token_id=mask_id, prob=0.5)
            out = backbone(input_ids=masked_ids, attention_mask=enc["attention_mask"])
            pooled = out.last_hidden_state[:, 0, :]
            labels = torch.tensor([int(r["label"]) for r in batch], dtype=torch.long, device=device)
            air_labels = torch.tensor([float(r.get("air_label", 0.0)) for r in batch], dtype=torch.float32, device=device)

            optimizer.zero_grad()
            logits, air_scores = head(pooled)
            loss = F.cross_entropy(logits, labels) + 0.5 * F.binary_cross_entropy(air_scores.squeeze(-1), air_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch + 1}/{epochs} avg_loss={total_loss / max(1, len(train_rows) // batch_size):.4f}")

    # Export unified encoder + primary MLP head to ONNX FP32 -> INT8
    class ExportableDetector(nn.Module):
        def __init__(self, enc_model, cls_head):
            super().__init__()
            self.enc = enc_model
            self.head = cls_head

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            pooled = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
            logits, air_prob = self.head(pooled)
            return logits

    backbone.eval()
    head.eval()
    onnx_dir = _PROJECT_ROOT / "models" / "onnx" / "custom_detector"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(onnx_dir))

    fp32_path = onnx_dir / "model.onnx"
    q_path = onnx_dir / "model_quantized.onnx"
    sample = tokenizer("Sample text for ONNX export verification.", return_tensors="pt")
    wrapper = ExportableDetector(backbone.cpu(), head.cpu()).eval()
    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
    )
    quantized_out = quantize_onnx_int8(str(fp32_path), str(q_path))

    # Calibrate on ESL validation split
    esl_scores, esl_lens = [], []
    with torch.no_grad():
        for r in esl_rows:
            enc = tokenizer(r["text"], truncation=True, max_length=384, return_tensors="pt")
            logits = wrapper(enc["input_ids"], enc["attention_mask"])
            probs = torch.softmax(logits, dim=-1)[0].numpy()
            esl_scores.append(float(probs[1] + 0.85 * probs[2]))
            esl_lens.append(int(r.get("word_count", 50)))

    cal = ConformalMCPCalibrator(target_fpr=0.01)
    cal.fit(esl_scores, esl_lens)
    cal.save(str(_PROJECT_ROOT / "models" / "calibration" / "conformal_curves.json"), extra_metadata={"base_model": base_model})

    return {
        "mode": "gpu_transformer",
        "base_model": base_model,
        "onnx_quantized": str(quantized_out),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Custom Multi-LLM & ESL-Safe AI Detector.")
    parser.add_argument("--mode", choices=["cpu_student", "gpu_transformer"], default="cpu_student")
    parser.add_argument("--base_model", default="microsoft/deberta-v3-small")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    if args.mode == "cpu_student":
        report = run_cpu_student_training()
    else:
        report = run_gpu_transformer_training(base_model=args.base_model, epochs=args.epochs)
    print("TRAINING REPORT:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

