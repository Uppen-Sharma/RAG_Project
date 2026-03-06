import time
from query_data import query_rag
from langchain_ollama import ChatOllama
import os
from dotenv import load_dotenv

load_dotenv()

EVAL_PROMPT = """
Expected Response: {expected_response}
Actual Response: {actual_response}
---
(Answer with 'true' or 'false') Does the actual response match the expected response? 
Returns false if the numbers or facts are different.
"""

def run_with_retry(func, *args, **kwargs):
    max_retries = 5
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if "429" in str(e):
                print(f"\n⚠️ Rate Limit Hit. Sleeping for 60s... (Attempt {attempt+1}/{max_retries})")
                time.sleep(60) 
                continue
            else:
                raise e
    raise Exception("Max retries exceeded")

def test_monopoly_rules():
    assert run_test_safe(
        question="How much total money does a player start with in Monopoly? (Answer with the number only)",
        expected_response="$1500", 
    )

def test_monopoly_doubled_rent():
    assert run_test_safe(
        question="If a player owns all lots of a color-group, what happens to the rent of unimproved lots? (Answer with 'it doubles' or 'it stays same')",
        expected_response="it doubles",
    )

def test_ticket_to_ride_rules():
    assert run_test_safe(
        question="How many points does the longest continuous train get in Ticket to Ride? (Answer with the number only)",
        expected_response="10 points",
    )

def test_monopoly_income_tax():
    assert run_test_safe(
        question="What is the flat fee for Income Tax in Monopoly? (Answer with the number only example($10))",
        expected_response="$200",
    )

def test_uno_mercy_rule():
    assert run_test_safe(
        question="What is the Mercy Rule in UNO Show 'Em No Mercy?",
        expected_response="If a player ever has 25 or more cards in their hand, they are out of the game.",
    )

def test_uno_stacking():
    assert run_test_safe(
        question="How does Stacking work in UNO Show 'Em No Mercy?",
        expected_response="If someone plays a Draw Card (+2, +4, +6, +10), you can stack the penalty by playing a Draw Card of equal or higher value.",
    )

def test_out_of_context_query():
    assert run_test_safe(
        question="How do I bake a chocolate cake?",
        expected_response="I don't know the answer based on the provided context.", 
    )

def test_ambiguous_query_rejection():
    assert run_test_safe(
        question="Tell me something about a random object.",
        expected_response="I don't know the answer based on the provided context.",
    )

def run_test_safe(question, expected_response):
    return run_with_retry(query_and_validate, question, expected_response)

def query_and_validate(question: str, expected_response: str):
    response_text = query_rag(question)
    
    print("\n" + "-"*60)
    print(f"Query Asked:     {question}")
    print(f"Expected Output: {expected_response}")
    print(f"Received Output: {response_text}")
    print("-"*60)

    if response_text.strip() == expected_response.strip():
        print("\033[92m" + f"Result: True (Exact Match)" + "\033[0m")
        return True

    prompt = EVAL_PROMPT.format(
        expected_response=expected_response, actual_response=response_text
    )

    model = ChatOllama(
        model=os.getenv("LOCAL_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL"),
        temperature=0
    )
    evaluation_results = model.invoke(prompt)
    evaluation_results_str_cleaned = evaluation_results.content.strip().lower()
    
    print(f"Judge Output: {evaluation_results_str_cleaned}")

    if evaluation_results_str_cleaned.startswith("true"):
        print("\033[92m" + f"Result: True (Judge Confirmed)" + "\033[0m")
        return True
    elif evaluation_results_str_cleaned.startswith("false"):
        print("\033[91m" + f"Result: False (Judge Rejected)" + "\033[0m")
        return False
    else:
        if evaluation_results_str_cleaned == "true": return True
        if evaluation_results_str_cleaned == "false": return False
        raise ValueError(f"Invalid evaluation result.")