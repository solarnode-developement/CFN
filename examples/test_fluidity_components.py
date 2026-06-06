import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.language.pcfg_engine import PCFGEngine, DiscourseLibrary

def main():
    pcfg = PCFGEngine()
    discourse = DiscourseLibrary()
    
    slots = {
        "n": "dog",
        "v": "runs",
        "adj": "happy",
        "adv": "quickly"
    }
    
    print("--- PCFG Generation ---")
    for _ in range(5):
        print(pcfg.generate(slots))
        
    print("\n--- Discourse Transitions ---")
    for cat in ["causal", "contrast", "addition", "example", "conclusion"]:
        print(f"{cat.capitalize()}: {discourse.get_transition(cat)}")

if __name__ == "__main__":
    main()
