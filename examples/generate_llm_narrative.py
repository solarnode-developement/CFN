from openai import OpenAI
import sys

def main():
    client = OpenAI()
    
    prompt = """
    The old lighthouse keeper, Elias, polished his lantern for the last time. 
    A storm was brewing, not just in the sky, but within the ancient walls of the lighthouse itself. 
    Write a short narrative exploring Elias's final night, the storm, and a secret the lighthouse has kept for centuries.
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": "You are a creative writer specializing in atmospheric and nuanced short stories."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        print("--- GPT-4.1-mini Narrative ---")
        if response.choices and response.choices[0].message:
            print(response.choices[0].message.content)
        else:
            print("Error: Empty response from LLM.")
    except Exception as e:
        print(f"Error during LLM generation: {e}")

if __name__ == "__main__":
    main()
