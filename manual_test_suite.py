import requests
import json
import time

BASE_URL = "http://localhost:8000/ask"
SLEEP_BETWEEN_TESTS = 10  # seconds — safe from Groq 30 RPM limit

# Colors for terminal output
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"
BOLD = "\033[1m"

def ask(question, session_id="test_session"):
    try:
        response = requests.post(
            BASE_URL,
            json={"question": question, "session_id": session_id},
            timeout=60
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def print_result(test_num, category, question, result, expected_intent):
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}Test {test_num} — {category}{RESET}")
    print(f"{YELLOW}Question:{RESET} {question}")

    if "error" in result:
        print(f"{RED}ERROR: {result['error']}{RESET}")
        return False

    actual_intent = result.get("intent", "NOT FOUND")
    answer = result.get("answer", "NO ANSWER")
    source = result.get("source", "NO SOURCE")

    # Check if intent matches
    intent_match = actual_intent == expected_intent

    print(f"{YELLOW}Expected Intent:{RESET} {expected_intent}")
    print(f"{YELLOW}Actual Intent:  {RESET} {actual_intent} {'✓' if intent_match else '✗'}")
    print(f"{YELLOW}Source:{RESET} {source}")
    print(f"{YELLOW}Answer:{RESET} {answer[:400]}{'...' if len(answer) > 400 else ''}")

    if not intent_match:
        print(f"{RED}INTENT MISMATCH — expected {expected_intent}, got {actual_intent}{RESET}")

    return intent_match


def run_tests():
    results = []
    test_num = 0

    print(f"\n{BOLD}{BLUE}{'='*60}{RESET}")
    print(f"{BOLD}{BLUE}   CHATBOT AUTOMATED TEST SUITE{RESET}")
    print(f"{BOLD}{BLUE}   Sleep: {SLEEP_BETWEEN_TESTS}s between tests{RESET}")
    print(f"{BOLD}{BLUE}{'='*60}{RESET}")

    # ── DATASET TESTS ──────────────────────────────────────────
    dataset_tests = [
        ("DATASET — Straightforward",   "What language do people speak in Qatar?",          "DATASET"),
        ("DATASET — Straightforward",   "Tell me about Qatar Vision 2030",                  "DATASET"),
        ("DATASET — Straightforward",   "What is the economy of Qatar based on?",           "DATASET"),
        ("DATASET — Straightforward",   "What food is Qatar famous for?",                   "DATASET"),
        ("DATASET — Straightforward",   "How many people live in Qatar?",                   "DATASET"),
        ("DATASET — Tricky Retrieval",  "What is gahwa?",                                   "DATASET"),
        ("DATASET — Tricky Retrieval",  "Which stadium hosted the World Cup final?",        "DATASET"),
        ("DATASET — Tricky Retrieval",  "What percentage of Qatar population are expats?",  "DATASET"),
        ("DATASET — Tricky Retrieval",  "What is machboos?",                                "DATASET"),
        ("DATASET — Tricky Retrieval",  "Who designed the Museum of Islamic Art?",          "DATASET"),
    ]

    # ── SUPERHERO TESTS ────────────────────────────────────────
    superhero_tests = [
        ("SUPERHERO — Straightforward", "What are Spider-Man powers?",                      "SUPERHERO"),
        ("SUPERHERO — Straightforward", "Tell me about Superman",                           "SUPERHERO"),
        ("SUPERHERO — Straightforward", "Who is Wonder Woman?",                             "SUPERHERO"),
        ("SUPERHERO — Tricky",          "How strong is Hulk?",                              "SUPERHERO"),
        ("SUPERHERO — Tricky",          "What is Iron Man real name?",                      "SUPERHERO"),
    ]

    # ── BOTH TESTS ─────────────────────────────────────────────
    both_tests = [
        ("BOTH",                        "Tell me about Qatar tourism and Batman",            "BOTH"),
        ("BOTH",                        "What is Qatar known for and who is Superman?",      "BOTH"),
        ("BOTH",                        "Qatar sports culture and Spider-Man abilities",     "BOTH"),
    ]

    # ── UNKNOWN TESTS ──────────────────────────────────────────
    unknown_tests = [
        ("UNKNOWN — Fallback",          "What is the weather in London?",                   "UNKNOWN"),
        ("UNKNOWN — Fallback",          "Who won the US election?",                         "UNKNOWN"),
        ("UNKNOWN — Fallback",          "What is the price of Bitcoin?",                    "UNKNOWN"),
        ("UNKNOWN — Fallback",          "Tell me a joke",                                   "UNKNOWN"),
    ]

    # ── EDGE CASE TESTS ────────────────────────────────────────
    edge_tests = [
        ("EDGE — Misspelled hero",      "Who is Spidermaan?",                               "SUPERHERO"),
        ("EDGE — Arabic input",         "ما هي عاصمة قطر؟",                                "DATASET"),
        ("EDGE — Very short",           "Qatar?",                                           "DATASET"),
        ("EDGE — Very short hero",      "Batman?",                                          "SUPERHERO"),
    ]

    # ── CHAT HISTORY TESTS ─────────────────────────────────────
    # These use the same session_id to test memory
    history_tests = [
        ("HISTORY — Follow up Qatar",   "Tell me about Qatar economy",                      "DATASET",    "history_session_1"),
        ("HISTORY — Follow up Qatar",   "What about its population?",                       "DATASET",    "history_session_1"),
        ("HISTORY — Follow up Hero",    "Tell me about Batman",                             "SUPERHERO",  "history_session_2"),
        ("HISTORY — Follow up Hero",    "What are his powers?",                             "SUPERHERO",  "history_session_2"),
    ]

    all_tests = dataset_tests + superhero_tests + both_tests + unknown_tests + edge_tests

    # Run standard tests
    for category, question, expected_intent in all_tests:
        test_num += 1
        result = ask(question)
        passed = print_result(test_num, category, question, result, expected_intent)
        results.append({
            "test": test_num,
            "category": category,
            "question": question,
            "expected": expected_intent,
            "actual": result.get("intent", "ERROR"),
            "passed": passed
        })
        print(f"{BLUE}Sleeping {SLEEP_BETWEEN_TESTS}s...{RESET}")
        time.sleep(SLEEP_BETWEEN_TESTS)

    # Run history tests with session tracking
    print(f"\n{BOLD}{YELLOW}{'='*60}{RESET}")
    print(f"{BOLD}{YELLOW}   CHAT HISTORY TESTS{RESET}")
    print(f"{BOLD}{YELLOW}{'='*60}{RESET}")

    for category, question, expected_intent, session_id in history_tests:
        test_num += 1
        result = ask(question, session_id=session_id)
        passed = print_result(test_num, category, question, result, expected_intent)
        results.append({
            "test": test_num,
            "category": category,
            "question": question,
            "expected": expected_intent,
            "actual": result.get("intent", "ERROR"),
            "passed": passed
        })
        print(f"{BLUE}Sleeping {SLEEP_BETWEEN_TESTS}s...{RESET}")
        time.sleep(SLEEP_BETWEEN_TESTS)

    # ── FINAL SUMMARY ──────────────────────────────────────────
    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    failed_count = total - passed_count

    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}   FINAL RESULTS{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")
    print(f"{GREEN}Passed: {passed_count}/{total}{RESET}")
    print(f"{RED}Failed: {failed_count}/{total}{RESET}")

    if failed_count > 0:
        print(f"\n{BOLD}{RED}Failed Tests:{RESET}")
        for r in results:
            if not r["passed"]:
                print(f"  Test {r['test']} — {r['category']}")
                print(f"    Question: {r['question']}")
                print(f"    Expected: {r['expected']} | Got: {r['actual']}")

    print(f"\n{BOLD}{'='*60}{RESET}")
    score_pct = (passed_count / total) * 100
    if score_pct == 100:
        print(f"{GREEN}{BOLD}PERFECT SCORE — All tests passed!{RESET}")
    elif score_pct >= 80:
        print(f"{YELLOW}{BOLD}GOOD — {score_pct:.0f}% passed. Fix the failures above.{RESET}")
    else:
        print(f"{RED}{BOLD}NEEDS WORK — {score_pct:.0f}% passed.{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")


if __name__ == "__main__":
    print(f"\n{YELLOW}Make sure your server is running on http://localhost:8000 before proceeding.{RESET}")
    print(f"{YELLOW}Press Enter to start tests or Ctrl+C to cancel...{RESET}")
    input()
    run_tests()