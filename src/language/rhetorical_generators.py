import random
from typing import List, Dict, Any, Tuple
from .fluidity_engine import FluidityEngine


class RhetoricalGenerator:
    """Base class for domain-specific rhetorical generators."""

    def __init__(self, fluidity: FluidityEngine):
        self.fluidity = fluidity

    def generate(self, focus: List[str], facts: List[tuple]) -> str:
        raise NotImplementedError("Subclasses must implement generate().")


class CreativeWritingGenerator(RhetoricalGenerator):
    """Generates engaging and atmospheric narratives."""

    def generate(self, focus: List[str], facts: List[tuple]) -> str:
        # Use narrative arc schema for stories
        return self.fluidity.weave_narrative(facts, schema_type="narrative_arc")



class MathGenerator(RhetoricalGenerator):
    """Generates precise and structured mathematical explanations."""

    def generate(self, focus: List[str], facts: List[tuple]) -> str:
        if not facts:
            return "No mathematical relationships were found to explain."
        
        lines = [f"To address the mathematical query regarding {focus[0].lower()}, we apply symbolic derivation." if focus else "Consider the following mathematical derivation:"]
        
        # Filter for mathematical relationships
        math_rels = ["EQUALS", "PLUS", "MINUS", "TIMES", "DIVIDED_BY", "GREATER_THAN", "LESS_THAN"]
        relevant_facts = [f for f in facts if f[1].upper() in math_rels or any(c.isdigit() for c in f[0] + f[2])]
        
        if not relevant_facts:
            relevant_facts = facts[:5] # Fallback
            
        for a, rel, b in relevant_facts:
            rel_phrase = rel.lower().replace("_", " ")
            if rel.upper() == "EQUALS": rel_phrase = "="
            elif rel.upper() == "PLUS": rel_phrase = "+"
            elif rel.upper() == "MINUS": rel_phrase = "-"
            
            lines.append(f"Given the relationship: {a} {rel_phrase} {b}.")
            
        lines.append("By substituting known values into the symbolic structure, we derive the logical conclusion.")
        return " ".join(lines)



class ReasoningGenerator(RhetoricalGenerator):
    """Generates clear and coherent logical reasoning chains."""

    def generate(self, focus: List[str], facts: List[tuple]) -> str:
        if not facts:
            return "Insufficient evidence was found to construct a reasoning chain."
        
        # Use analytical schema for reasoning
        return self.fluidity.weave_narrative(facts, schema_type="analytical")



class DataAnalysisGenerator(RhetoricalGenerator):
    """Generates insightful interpretations of data and trends."""

    def generate(self, focus: List[str], facts: List[tuple]) -> str:
        if not facts:
            return "No data patterns were identified for analysis."
            
        lines = [f"Analysis of the dataset focusing on {', '.join(focus)} indicates several core patterns." if focus else "The data analysis reveals several significant trends."]
        
        for a, rel, b in facts[:8]:
            if rel.upper() in ["CORRELATES", "INCREASES", "DECREASES", "RESULTS_IN"]:
                verb = "demonstrates a positive correlation with" if rel.upper() == "CORRELATES" else rel.lower().replace("_", " ")
                lines.append(f"The evidence shows that {a} {verb} {b}.")
            else:
                lines.append(f"Observationally, {a} is linked to {b} via a {rel.lower()} relationship.")
        
        lines.append("In conclusion, the symbolic field suggests a robust and predictable structure within the observed data points.")
        return " ".join(lines)



class CodingGenerator(RhetoricalGenerator):
    """Generates code-oriented explanations and structured snippets."""

    def generate(self, focus: List[str], facts: List[tuple]) -> str:
        subject = focus[0].lower() if focus else "the program"
        lines = [f"Implementation strategy for {subject}:", ""]
        lines.append("```python")
        
        # Group facts by source to create functions
        funcs = {}
        for a, rel, b in facts[:10]:
            if a not in funcs: funcs[a] = []
            funcs[a].append((rel, b))
            
        for func_name, relations in funcs.items():
            lines.append(f"def {func_name.lower()}():")
            lines.append(f'    """Symbolic implementation of {func_name}."""')
            for rel, b in relations:
                lines.append(f"    # {rel} -> {b}")
            lines.append(f"    return {relations[0][1].lower()}")
            lines.append("")
            
        lines.append("```")
        lines.append("")
        lines.append("This implementation reflects the symbolic relationships discovered in the concept graph.")
        return "\n".join(lines)

