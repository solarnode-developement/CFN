import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cfn import CFN

def run_benchmark(name, prompt, training_text):
    print(f"\n=== {name} Benchmark ===")
    cfn = CFN()
    if training_text:
        cfn.train_text(training_text)
    
    print(f"Prompt: {prompt}")
    result = cfn.ask(prompt)
    print(f"Response:\n{result}")
    # To get the intent, we use cfn.reason which returns the full ReasoningResult
    reason_result = cfn.reason(prompt)
    print(f"Detected Intent: {reason_result.semantic_plan['intent']}")
    print("-" * 30)

def main():
    # 1. Writing Benchmark
    run_benchmark(
        "Writing",
        "Tell a story about a brave knight and a dragon.",
        "Knight is brave. Dragon is ancient. Knight fights Dragon. Dragon breathes fire."
    )

    # 2. Math Benchmark
    run_benchmark(
        "Math",
        "Calculate the value of X if X equals Y plus Z.",
        "X equals Y plus Z. Y is 10. Z is 20."
    )

    # 3. Reasoning Benchmark
    run_benchmark(
        "Reasoning",
        "Why did the knight fight the dragon?",
        "Knight is brave. Dragon is ancient. Knight fights Dragon because Dragon stole gold. Gold is precious."
    )

    # 4. Data Analysis Benchmark
    run_benchmark(
        "Data Analysis",
        "Analyze the trend between temperature and ice cream sales.",
        "Temperature correlates with Sales. Sales increases with Heat. Heat results from Temperature."
    )

    # 5. Coding Benchmark
    run_benchmark(
        "Coding",
        "Implement a function for calculating area.",
        "Area equals Width times Height. Function calculates Area. Area is property of Shape."
    )

if __name__ == "__main__":
    main()
