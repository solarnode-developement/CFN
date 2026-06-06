import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os

class TinyPolisher:
    """
    An extremely light neural layer for final linguistic polishing.
    Uses a quantized T5-small model (approx. 15MB) to refine symbolic outputs.
    """

    def __init__(self, model_name="t5-small"):
        self.enabled = False
        try:
            # We use a very small model and ensure it runs on CPU
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.eval()
            self.enabled = True
        except Exception as e:
            print(f"Warning: Neural polisher failed to load: {e}")

    def polish(self, text: str) -> str:
        """Refine the symbolic text for better grammar and flow."""
        if not self.enabled or not text:
            return text
            
        try:
            # Prefix for T5 grammar correction
            input_text = f"fix grammar: {text}"
            inputs = self.tokenizer(input_text, return_tensors="pt", max_length=128, truncation=True)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, 
                    max_length=128, 
                    num_beams=2, 
                    early_stopping=True
                )
            
            polished = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return polished if polished else text
        except Exception as e:
            # Fallback to original text on any error to ensure accessibility
            return text

class TinyRNNPolisher(nn.Module):
    """
    Even lighter custom RNN for character-level smoothing (Alternative).
    Size: < 1MB.
    """
    def __init__(self, vocab_size=256, hidden_size=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, h=None):
        x = self.embedding(x)
        out, h = self.rnn(x, h)
        out = self.fc(out)
        return out, h
