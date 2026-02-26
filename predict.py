"""
Binoculars AI Detection — Cog Predictor for Replicate
=====================================================

Implements the Binoculars algorithm (ICML 2024) for zero-shot detection of
LLM-generated text using Falcon-7B (observer) and Falcon-7B-instruct (performer).

Score interpretation:
  - score < 0.8536  → "Most likely AI-generated"  (low-FPR threshold, 0.01% FPR)
  - score < 0.9015  → "Most likely AI-generated"  (accuracy threshold)
  - score >= 0.9015 → "Most likely human-generated"

Reference: https://github.com/ahans30/Binoculars
"""

from typing import Any
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from cog import BasePredictor, Input

# ── Constants ────────────────────────────────────────────────────────────────

BINOCULARS_ACCURACY_THRESHOLD = 0.9015310749276843
BINOCULARS_FPR_THRESHOLD = 0.8536432310785527

MODEL_CACHE = "/src/model_cache"
OBSERVER_MODEL = "tiiuae/falcon-7b"
PERFORMER_MODEL = "tiiuae/falcon-7b-instruct"

# ── Metric functions (from Binoculars paper) ─────────────────────────────────

ce_loss_fn = nn.CrossEntropyLoss(reduction="none")
softmax_fn = nn.Softmax(dim=-1)


def compute_perplexity(encoding, logits, temperature: float = 1.0):
    """Compute token-level perplexity of performer model on the input."""
    shifted_logits = logits[..., :-1, :].contiguous() / temperature
    shifted_labels = encoding.input_ids[..., 1:].contiguous()
    shifted_attention_mask = encoding.attention_mask[..., 1:].contiguous()

    ppl = (
        ce_loss_fn(shifted_logits.transpose(1, 2), shifted_labels)
        * shifted_attention_mask
    ).sum(1) / shifted_attention_mask.sum(1)

    return ppl.to("cpu").float().numpy()


def compute_cross_entropy(p_logits, q_logits, encoding, pad_token_id, temperature: float = 1.0):
    """Compute cross-entropy between observer (p) and performer (q) distributions."""
    vocab_size = p_logits.shape[-1]
    total_tokens = q_logits.shape[-2]

    p_scores = p_logits / temperature
    q_scores = q_logits / temperature

    p_proba = softmax_fn(p_scores).view(-1, vocab_size)
    q_scores_flat = q_scores.view(-1, vocab_size)

    ce = ce_loss_fn(input=q_scores_flat, target=p_proba).view(-1, total_tokens)
    padding_mask = (encoding.input_ids != pad_token_id).type(torch.uint8)

    agg_ce = ((ce * padding_mask).sum(1) / padding_mask.sum(1)).to("cpu").float().numpy()
    return agg_ce


# ── Cog Predictor ────────────────────────────────────────────────────────────

class BinocularsPredictor(BasePredictor):
    def setup(self) -> None:
        """Load both Falcon-7B models into GPU memory."""
        torch.set_grad_enabled(False)

        self.observer_model = AutoModelForCausalLM.from_pretrained(
            OBSERVER_MODEL,
            cache_dir=MODEL_CACHE,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        self.performer_model = AutoModelForCausalLM.from_pretrained(
            PERFORMER_MODEL,
            cache_dir=MODEL_CACHE,
            device_map={"": "cuda:0"},
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        self.observer_model.eval()
        self.performer_model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            OBSERVER_MODEL,
            cache_dir=MODEL_CACHE,
        )
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.inference_mode()
    def predict(
        self,
        text: str = Input(description="Text to analyse for AI generation"),
        mode: str = Input(
            description="Detection mode: 'low-fpr' (0.01% false positive) or 'accuracy' (balanced)",
            default="low-fpr",
            choices=["low-fpr", "accuracy"],
        ),
        max_length: int = Input(
            description="Maximum tokens to process (longer text is truncated)",
            default=512,
            ge=64,
            le=2048,
        ),
    ) -> Any:
        """
        Compute Binoculars score for the input text.

        Returns a JSON object with:
          - score: float — the Binoculars ratio (lower = more likely AI)
          - prediction: str — "ai" or "human"
          - threshold: float — the threshold used for classification
          - mode: str — the detection mode used
        """
        threshold = (
            BINOCULARS_FPR_THRESHOLD if mode == "low-fpr" else BINOCULARS_ACCURACY_THRESHOLD
        )

        # Tokenize
        encodings = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
        ).to("cuda:0")

        # Forward pass through both models
        observer_logits = self.observer_model(**encodings).logits
        performer_logits = self.performer_model(**encodings).logits
        torch.cuda.synchronize()

        # Compute Binoculars score = perplexity / cross-entropy
        ppl = compute_perplexity(encodings, performer_logits)
        x_ppl = compute_cross_entropy(
            observer_logits, performer_logits, encodings, self.tokenizer.pad_token_id
        )
        score = float(ppl[0] / x_ppl[0])

        prediction = "ai" if score < threshold else "human"

        return {
            "score": round(score, 6),
            "prediction": prediction,
            "threshold": threshold,
            "mode": mode,
            "tokens_processed": encodings.input_ids.shape[1],
        }
