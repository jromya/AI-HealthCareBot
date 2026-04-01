# Add the project root to path so we can import Health_App.gui
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from Health_App.gui import chatbot_response

def test_query(query):
    print(f"\nQuery: {query}")
    response = chatbot_response(query)
    print(f"Response: {response}")

if __name__ == "__main__":
    print("--- TESTING ENHANCED MEDICAL RETRIEVAL ---")
    
    # Test cases for previously failing or irrelevant queries
    test_query("What is a dark spot on skin?")
    test_query("I have an asymmetric dark spot on my arm")
    test_query("high bp symptoms")
    test_query("heart attack advice")
    test_query("tell me about melanoma")

    print("\n--- TEST COMPLETE ---")
