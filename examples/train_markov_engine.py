import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.language.markov_engine import MarkovStyleEngine

# A small synthetic corpus representing diverse linguistic patterns and transitions
corpus = """
The essence of discovery lies in the persistent pursuit of the unknown. 
In the realm of logic, every effect must have a cause, and every cause leads to an inevitable effect.
Furthermore, it is important to consider the broader context of these conceptual relationships.
On the other hand, the complexity of a system is often hidden behind a facade of simplicity.
Consequently, we must delve deeper into the underlying structures to truly understand the phenomenon.
For instance, the way a dog interacts with its environment reveals a sophisticated network of instincts.
To summarize, the integration of symbolic reasoning and statistical patterns offers a powerful path forward.
The sun rises in the east and sets in the west, a constant cycle in a changing world.
Life is a journey of continuous learning and adaptation to new challenges.
Knowledge is the key that unlocks the doors to infinite possibilities.
"""

def main():
    engine = MarkovStyleEngine(order=2)
    engine.train(corpus)
    
    print("Markov Engine Stats:", engine.get_stats())
    
    # Test generation
    context = ["the", "essence"]
    next_word = engine.generate_next(context)
    print(f"Next word after '{' '.join(context)}': {next_word}")
    
    context = ["every", "cause"]
    next_word = engine.generate_next(context)
    print(f"Next word after '{' '.join(context)}': {next_word}")

if __name__ == "__main__":
    main()
