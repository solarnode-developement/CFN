#!/usr/bin/env python3
"""Build a small CFN example model."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cfn import CFN

cfn = CFN()
cfn.train_text(
    "Dog is animal. Dog is pet. Dog is mammal. Cat is mammal. Horse is mammal. "
    "Mammal has warm blood. Bird is animal. Robin is bird. Bird has feathers. "
    "Fire causes heat. Heat causes expansion."
)
out = ROOT / "examples" / "example_model.cfml"
cfn.save(str(out))
print(f"Saved {out}")
print(cfn.ask("What is a dog?"))
