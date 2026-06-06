import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.language.fluidity_engine import FluidityEngine

# Extended corpus for more 'atmospheric' Markov training
atmosphere_corpus = """
The old lighthouse stood as a sentinel against the relentless sea.
Elias, with weathered hands, polished the glass lantern for the final time.
Outside, a storm was brewing, dark clouds gathering on the horizon like a malevolent army.
Inside the ancient walls, a different kind of storm raged—a tempest of memories and regrets.
For centuries, the lighthouse had kept a secret, a mystery buried beneath the cold stone floors.
The light from the lantern flickered, casting long, dancing shadows across the room.
As the first thunder rolled, Elias felt the weight of the secret pressing upon him.
Ultimately, the truth must come to light, even in the heart of the most violent storm.
The sea roared, its waves crashing against the rocks with a primal fury.
In the end, only the light remains, a beacon of hope in a world of darkness.
"""

def main():
    engine = FluidityEngine()
    engine.train_markov(atmosphere_corpus)
    
    # Define facts based on the creative prompt
    facts = [
        ("Elias", "POLISHED", "Lantern"),
        ("Storm", "BREWING", "Sky"),
        ("Lighthouse", "KEPT", "Secret"),
        ("Secret", "BURIED", "Walls"),
        ("Elias", "FEELS", "Storm_Within"),
        ("Light", "REMAINS", "End")
    ]
    
    # Custom synonyms for this task
    engine.synonyms.update({
        "ELIAS": ["the old keeper", "the weathered man", "Elias"],
        "LANTERN": ["glass lantern", "guiding light", "beacon"],
        "STORM": ["tempest", "brewing gale", "violent storm"],
        "SKY": ["darkened horizon", "gathering clouds", "firmament"],
        "LIGHTHOUSE": ["ancient sentinel", "stone tower", "lighthouse"],
        "SECRET": ["ancient mystery", "hidden truth", "long-kept secret"],
        "WALLS": ["cold stone", "ancient masonry", "weathered structure"],
        "STORM_WITHIN": ["internal tempest", "raging memories", "inner turmoil"],
        "END": ["final night", "closing chapter", "conclusion"],
    })

    print("--- CFN Fluid Narrative ---")
    narrative = engine.weave_narrative(facts)
    print(narrative)

if __name__ == "__main__":
    main()
