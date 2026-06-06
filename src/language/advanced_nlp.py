import random
import collections
from typing import List, Dict, Any, Tuple


class DiscourseSchemaEngine:
    """
    Advanced non-neural engine that applies structured discourse schemas 
    (e.g., Problem-Solution, Claim-Evidence, Narrative Arc) to fact sets.
    """

    def __init__(self):
        self.schemas = {
            "problem_solution": [
                {"role": "problem", "transition": "The core challenge lies in"},
                {"role": "mechanism", "transition": "This is driven by"},
                {"role": "solution", "transition": "To address this, we observe that"},
                {"role": "outcome", "transition": "Ultimately, this leads to"}
            ],
            "narrative_arc": [
                {"role": "exposition", "transition": "In the beginning,"},
                {"role": "rising_action", "transition": "As events unfolded,"},
                {"role": "climax", "transition": "The situation reached a peak when"},
                {"role": "resolution", "transition": "In the end,"}
            ],
            "analytical": [
                {"role": "thesis", "transition": "The primary analysis suggests that"},
                {"role": "evidence", "transition": "This is supported by the fact that"},
                {"role": "contrast", "transition": "However, we must also consider that"},
                {"role": "synthesis", "transition": "By synthesizing these points, we conclude"}
            ]
        }

    def apply_schema(self, facts: List[Tuple[str, str, str]], schema_type: str) -> List[str]:
        """Apply a discourse schema to a set of facts."""
        schema = self.schemas.get(schema_type, self.schemas["analytical"])
        sentences = []
        
        for i, fact in enumerate(facts[:len(schema)]):
            step = schema[i]
            a, rel, b = fact
            fact_text = f"{a} {rel.lower().replace('_', ' ')} {b}"
            sentences.append(f"{step['transition']} {fact_text}.")
            
        return sentences


class StochasticLexicalSelector:
    """
    A non-neural lexical selector that uses simple collocation probabilities 
    and word-length weighting to select 'natural' word variants.
    """

    def __init__(self):
        # Mock collocation data: mapping a word to its preferred followers
        self.collocations = {
            "highly": ["sophisticated", "efficient", "effective", "complex"],
            "deeply": ["integrated", "rooted", "connected", "understood"],
            "robust": ["structure", "framework", "system", "foundation"],
            "ancient": ["sentinel", "mystery", "walls", "secret"],
            "brave": ["knight", "warrior", "hero", "defender"]
        }
        
    def select_variant(self, word: str, context_word: str = None) -> str:
        """Select a word variant based on context and 'complexity' weighting."""
        # In a real system, this would use a large N-gram database.
        # Here we use a symbolic approximation.
        if context_word and context_word.lower() in self.collocations:
            return random.choice(self.collocations[context_word.lower()])
            
        # Fallback to random choice if no collocation is found
        return word
