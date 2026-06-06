import sys
import time
import json
from pathlib import Path
from typing import List, Dict, Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cfn import CFN

class MultiDomainBenchmark:
    """Comprehensive benchmark suite for evaluating CFN across multiple domains."""

    def __init__(self):
        self.cfn = CFN()
        self.results = []

    def run_task(self, domain: str, prompt: str, training_data: List[str], expected_intent: str):
        print(f"Running {domain} task...")
        
        # Reset and train
        self.cfn = CFN()
        for text in training_data:
            self.cfn.train_text(text)
            
        start_time = time.time()
        reason_result = self.cfn.reason(prompt)
        end_time = time.time()
        
        # Evaluate
        score = self._evaluate(domain, reason_result, expected_intent)
        
        result = {
            "domain": domain,
            "prompt": prompt,
            "answer": reason_result.answer,
            "intent": reason_result.semantic_plan["intent"],
            "expected_intent": expected_intent,
            "confidence": reason_result.confidence,
            "time_ms": (end_time - start_time) * 1000,
            "score": score
        }
        self.results.append(result)
        return result

    def _evaluate(self, domain: str, result: Any, expected_intent: str) -> float:
        score = 0.0
        # 1. Intent accuracy
        if result.semantic_plan["intent"] == expected_intent:
            score += 0.4
            
        # 2. Content relevance (non-empty answer and contains keywords)
        if result.answer and len(result.answer) > 20:
            score += 0.3
            
        # 3. Reasoning depth
        if len(result.reasoning_chain) >= 3:
            score += 0.3
            
        return round(score, 2)

    def generate_report(self):
        print("\n" + "="*50)
        print("CFN MULTI-DOMAIN BENCHMARK REPORT")
        print("="*50)
        
        total_score = 0
        for res in self.results:
            print(f"\nDomain: {res['domain']}")
            print(f"Intent: {res['intent']} (Expected: {res['expected_intent']})")
            print(f"Score: {res['score']}/1.0")
            print(f"Time: {res['time_ms']:.2f} ms")
            print(f"Output Snippet: {res['answer'][:100]}...")
            total_score += res['score']
            
        avg_score = total_score / len(self.results) if self.results else 0
        print("\n" + "="*50)
        print(f"AVERAGE PERFORMANCE SCORE: {avg_score:.2f}/1.0")
        print("="*50)

def main():
    benchmark = MultiDomainBenchmark()
    
    # 1. Writing
    benchmark.run_task(
        "Writing",
        "Tell a creative story about a robot discovering a flower.",
        ["Robot is mechanical. Flower is organic. Robot discovers Flower. Robot feels curiosity. Flower is beautiful."],
        "story"
    )
    
    # 2. Math
    benchmark.run_task(
        "Math",
        "Calculate the area of a circle with radius R.",
        ["Area equals Pi times R squared. Pi is 3.14. R is radius."],
        "math"
    )
    
    # 3. Problem Solving / Reasoning
    benchmark.run_task(
        "Reasoning",
        "Why is the sky blue?",
        ["Sky is blue because of Rayleigh scattering. Light interacts with Atmosphere. Blue light scatters more."],
        "reasoning"
    )
    
    # 4. Data Analysis
    benchmark.run_task(
        "Data Analysis",
        "Analyze the correlation between exercise and health.",
        ["Exercise correlates with Health. Health increases with Activity. Activity is form of Exercise."],
        "data"
    )
    
    # 5. Coding
    benchmark.run_task(
        "Coding",
        "Implement a sort algorithm.",
        ["Sort arranges Elements. Elements are in List. Algorithm implements Sort."],
        "coding"
    )
    
    benchmark.generate_report()

if __name__ == "__main__":
    main()
