import random
from typing import List, Dict, Tuple, Optional


class PCFGEngine:
    """A Probabilistic Context-Free Grammar engine for varied sentence construction."""

    def __init__(self):
        # Default grammar rules with probabilities
        self.rules: Dict[str, List[Tuple[List[str], float]]] = {
            "S": [
                (["NP", "VP", "."], 0.8),
                (["NP", "VP", "AdvP", "."], 0.2),
            ],
            "NP": [
                (["Det", "Adj", "N"], 0.2),
                (["Det", "N"], 0.6),
                (["N"], 0.2),
            ],
            "VP": [
                (["V", "NP_OBJ"], 0.8),
                (["V"], 0.2),
            ],
            "NP_OBJ": [
                (["Det", "N_OBJ"], 0.6),
                (["N_OBJ"], 0.4),
            ],
            "AdvP": [
                (["Adv"], 0.7),
                (["Adv", "Adv"], 0.3),
            ],
            "Det": [
                (["the"], 0.6),
                (["a"], 0.3),
                (["this"], 0.1),
            ],
            "Adj": [
                (["{adj}"], 1.0),
            ],
            "N": [
                (["{n_a}"], 1.0),
            ],
            "N_OBJ": [
                (["{n_b}"], 1.0),
            ],
            "V": [
                (["{v}"], 1.0),
            ],
            "Adv": [
                (["{adv}"], 1.0),
            ],
            "Pronoun": [
                (["it"], 0.7),
                (["they"], 0.3),
            ],
        }

    def generate(self, slots: Dict[str, str]) -> str:
        """Generate a sentence by expanding the grammar and filling slots."""
        tokens = self._expand("S")
        # Fill placeholders with provided slots
        sentence = []
        for t in tokens:
            if t.startswith("{") and t.endswith("}"):
                key = t[1:-1]
                sentence.append(slots.get(key, t))
            else:
                sentence.append(t)
        
        # Join and clean up punctuation
        raw = " ".join(sentence)
        clean = raw.replace(" .", ".").replace(" ,", ",")
        return clean[0].upper() + clean[1:]

    def _expand(self, symbol: str) -> List[str]:
        """Recursively expand a non-terminal symbol based on probabilities."""
        if symbol not in self.rules:
            return [symbol]

        options = self.rules[symbol]
        choices = [opt[0] for opt in options]
        weights = [opt[1] for opt in options]
        
        selected = random.choices(choices, weights=weights, k=1)[0]
        
        result = []
        for s in selected:
            result.extend(self._expand(s))
        return result


class DiscourseLibrary:
    """A library of symbolic discourse markers and transition patterns."""

    def __init__(self):
        self.transitions = {
            "causal": [
                "Consequently,",
                "As a result,",
                "This leads to",
                "Because of this,",
                "Therefore,",
            ],
            "contrast": [
                "However,",
                "In contrast,",
                "On the other hand,",
                "Nevertheless,",
                "Despite this,",
            ],
            "addition": [
                "Furthermore,",
                "Moreover,",
                "In addition,",
                "Additionally,",
                "Also,",
            ],
            "example": [
                "For instance,",
                "For example,",
                "Specifically,",
                "To illustrate this,",
            ],
            "conclusion": [
                "In summary,",
                "To conclude,",
                "Ultimately,",
                "In essence,",
            ],
        }

    def get_transition(self, category: str) -> str:
        """Retrieve a random transition phrase for a given category."""
        options = self.transitions.get(category, [""])
        return random.choice(options)
