import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cfn import CFN, LanguageEngine

def main():
    cfn = CFN()
    cfn.train_text("Dog is animal. Dog is pet. Animal has life. Fire causes heat. Heat causes expansion.")
    
    # Force standard explanation
    print("--- Standard Output ---")
    standard_engine = LanguageEngine(cfn.graph)
    # Mocking the fluidity engine to be None to force standard output
    standard_engine.fluidity = None
    semantic_plan = {
        "intent": "explanation",
        "focus": ["DOG"],
        "activated": [("DOG", 1.0), ("ANIMAL", 0.8)],
        "facts": ["DOG IS_A ANIMAL", "DOG RELATED_TO PET", "ANIMAL HAS LIFE"]
    }
    print(standard_engine.construct(semantic_plan))
    
    print("\n--- Fluid Output ---")
    fluid_engine = LanguageEngine(cfn.graph)
    # Fluidity engine is initialized by default if available
    print(fluid_engine.construct(semantic_plan))

if __name__ == "__main__":
    main()
