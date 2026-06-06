import collections
import random
import re
from typing import List, Dict, Tuple, Optional


class MarkovStyleEngine:
    """A non-neural word transition model using N-grams to enhance linguistic fluidity."""

    def __init__(self, order: int = 3):
        self.order = order
        self.model: Dict[Tuple[str, ...], Dict[str, int]] = collections.defaultdict(
            lambda: collections.defaultdict(int)
        )
        self.vocabulary = set()

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenizer for cleaning and splitting text."""
        # Normalize whitespace and separate punctuation
        text = re.sub(r"([.,!?;:])", r" \1 ", text.lower())
        tokens = [t for t in text.split() if t.strip()]
        return tokens

    def train(self, text: str):
        """Train the Markov model on a given text corpus."""
        tokens = self._tokenize(text)
        self.vocabulary.update(tokens)

        if len(tokens) <= self.order:
            return

        for i in range(len(tokens) - self.order):
            context = tuple(tokens[i : i + self.order])
            next_word = tokens[i + self.order]
            self.model[context][next_word] += 1

    def generate_next(self, context_tokens: List[str], temperature: float = 1.0) -> Optional[str]:
        """Predict the next word based on the current context."""
        if len(context_tokens) < self.order:
            return None

        context = tuple(context_tokens[-self.order :])
        candidates = self.model.get(context)

        if not candidates:
            return None

        # Apply temperature-based sampling
        words = list(candidates.keys())
        counts = list(candidates.values())

        if temperature <= 0:
            # Greedy: pick the most frequent
            return words[counts.index(max(counts))]

        # Adjust weights by temperature
        weights = [c ** (1 / temperature) for c in counts]
        return random.choices(words, weights=weights, k=1)[0]

    def smooth_sentence(self, sentence_tokens: List[str], iterations: int = 3) -> List[str]:
        """Refine a sentence by suggesting more idiomatic word choices based on the model."""
        if len(sentence_tokens) <= self.order:
            return sentence_tokens

        refined = list(sentence_tokens)
        for _ in range(iterations):
            for i in range(self.order, len(refined)):
                # Try to see if the model has a better suggestion for the current word
                context = refined[i - self.order : i]
                suggestion = self.generate_next(context, temperature=0.5)
                if suggestion and suggestion != refined[i] and random.random() < 0.3:
                    # Only replace if the suggestion is highly probable or to add variety
                    refined[i] = suggestion

        return refined

    def get_stats(self) -> Dict:
        """Return basic statistics about the trained model."""
        return {
            "order": self.order,
            "contexts": len(self.model),
            "vocabulary_size": len(self.vocabulary),
        }
