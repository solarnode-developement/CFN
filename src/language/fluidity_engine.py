import random
from typing import List, Dict, Optional
from .markov_engine import MarkovStyleEngine
from .pcfg_engine import PCFGEngine, DiscourseLibrary
from .advanced_nlp import DiscourseSchemaEngine, StochasticLexicalSelector


class FluidityEngine:
    """Orchestrator for non-neural linguistic fluidity, creativity, and nuance."""

    def __init__(self, markov_order: int = 2):
        self.markov = MarkovStyleEngine(order=markov_order)
        self.pcfg = PCFGEngine()
        self.discourse = DiscourseLibrary()
        self.schema_engine = DiscourseSchemaEngine()
        self.lexical_selector = StochasticLexicalSelector()
        self.synonyms = {
            "DOG": ["canine", "hound", "pooch", "domestic dog"],
            "ANIMAL": ["creature", "living being", "organism", "beast"],
            "FIRE": ["flame", "blaze", "conflagration", "heat source"],
            "HEAT": ["warmth", "high temperature", "thermal energy"],
            "CAUSE": ["leads to", "triggers", "induces", "results in"],
            "IS_A": ["is a type of", "can be classified as", "represents a"],
        }

    def train_markov(self, text: str):
        """Train the underlying Markov model."""
        self.markov.train(text)

    def _get_variant(self, concept: str) -> str:
        """Get a lexical variant for a concept to avoid repetition."""
        options = self.synonyms.get(concept.upper(), [concept.lower()])
        return random.choice(options)

    def construct_fluid_sentence(self, concept_a: str, relationship: str, concept_b: str) -> str:
        """Construct a fluid sentence expressing a relationship between two concepts."""
        a_var = self._get_variant(concept_a)
        b_var = self._get_variant(concept_b)
        
        # For the relationship, we use a simple mapping or the provided string
        rel_map = {
            "IS_A": "is a type of",
            "HAS": "possesses",
            "CAUSE": "leads to",
            "RESULTS_IN": "triggers",
        }
        rel_phrase = rel_map.get(relationship.upper(), relationship.lower())

        slots = {
            "n_a": a_var,
            "n_b": b_var,
            "v": rel_phrase,
            "adj": "vital",
            "adv": "naturally"
        }

        # Generate from PCFG
        sentence = self.pcfg.generate(slots)
        
        # Optional: Markov smoothing could be too aggressive for small models, 
        # so we'll skip it for the base case or use it very lightly.
        return sentence

    def weave_narrative(self, facts: List[tuple], schema_type: str = "analytical") -> str:
        """Combine multiple facts into a coherent narrative with discourse markers and schemas."""
        if not facts:
            return ""

        # Try applying a discourse schema for structured reasoning
        if len(facts) >= 3 and schema_type:
            schema_sentences = self.schema_engine.apply_schema(facts, schema_type)
            # Post-process with lexical selector
            refined_sentences = []
            for s in schema_sentences:
                words = s.split()
                new_words = []
                for k, w in enumerate(words):
                    context = words[k-1] if k > 0 else None
                    new_words.append(self.lexical_selector.select_variant(w, context))
                refined_sentences.append(" ".join(new_words))
            return " ".join(refined_sentences)

        # Fallback to standard weaving with discourse markers
        sentences = []
        for i, (a, rel, b) in enumerate(facts):
            sentence = self.construct_fluid_sentence(a, rel, b)
            
            if i > 0:
                category = "addition"
                if i == len(facts) - 1:
                    category = "conclusion"
                elif random.random() < 0.3:
                    category = "example"
                
                marker = self.discourse.get_transition(category)
                sentence = f"{marker} {sentence[0].lower() + sentence[1:]}"
            
            sentences.append(sentence)

        return " ".join(sentences)

