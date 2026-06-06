import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.language.fluidity_engine import FluidityEngine

# Corpus for Markov training to give it some 'style'
style_corpus = """
The domestic dog is a type of canine that has lived alongside humans for millennia.
This creature is a living being with complex social structures.
Furthermore, fire leads to warmth and represents a significant heat source in nature.
High temperature results in thermal energy which triggers various physical changes.
Ultimately, the organism can be classified as a member of the animal kingdom.
"""

def main():
    engine = FluidityEngine()
    engine.train_markov(style_corpus)
    
    facts = [
        ("Dog", "IS_A", "Animal"),
        ("Animal", "HAS", "Life"),
        ("Fire", "CAUSE", "Heat"),
        ("Heat", "CAUSE", "Expansion")
    ]
    
    print("--- Narrative Generation ---")
    narrative = engine.weave_narrative(facts)
    print(narrative)

if __name__ == "__main__":
    main()
