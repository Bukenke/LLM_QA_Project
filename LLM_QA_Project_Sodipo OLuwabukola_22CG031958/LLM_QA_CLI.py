"""
LLM Question-Answering CLI Application
Part A: Command-Line Interface for Q&A using LLM API
"""

import os
import re
import string
from openai import OpenAI

def preprocess_question(question):
    """
    Preprocess the user's question:
    - Lowercase conversion
    - Tokenization
    - Punctuation removal (optional, preserving question marks)
    """
    # Lowercase
    question_lower = question.lower()
    
    # Remove extra whitespace
    question_clean = ' '.join(question_lower.split())
    
    # Tokenization (split by spaces)
    tokens = question_clean.split()
    
    # Optional: Remove punctuation except question marks
    tokens_cleaned = []
    for token in tokens:
        # Keep the token but remove trailing punctuation except '?'
        cleaned = token.rstrip(string.punctuation.replace('?', ''))
        if cleaned:
            tokens_cleaned.append(cleaned)
    
    processed_question = ' '.join(tokens_cleaned)
    
    return processed_question, tokens_cleaned

def query_llm(question, api_key=None):
    """
    Send the question to OpenAI API and get response
    You can replace this with other LLM APIs (Groq, Cohere, etc.)
    """
    try:
        # Initialize OpenAI client
        client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
        
        # Create the prompt
        prompt = f"Please answer the following question concisely and accurately:\n\n{question}"
        
        # Call the API
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions accurately and concisely."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.7
        )
        
        # Extract the answer
        answer = response.choices[0].message.content.strip()
        return answer
    
    except Exception as e:
        return f"Error: {str(e)}"

def main():
    """
    Main CLI function
    """
    print("=" * 60)
    print("LLM Question-Answering System (CLI)")
    print("=" * 60)
    print("\nNote: Make sure to set your OPENAI_API_KEY environment variable")
    print("or the system will prompt you to enter it.\n")
    
    # Check for API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        api_key = input("Enter your OpenAI API key: ").strip()
        if not api_key:
            print("Error: API key is required!")
            return
    
    while True:
        print("\n" + "-" * 60)
        question = input("\nEnter your question (or 'quit' to exit): ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\nThank you for using the LLM Q&A System. Goodbye!")
            break
        
        if not question:
            print("Please enter a valid question.")
            continue
        
        # Step 1: Preprocess the question
        print("\n[Processing...]")
        processed_question, tokens = preprocess_question(question)
        
        print(f"\nOriginal Question: {question}")
        print(f"Processed Question: {processed_question}")
        print(f"Tokens: {tokens}")
        
        # Step 2: Query the LLM
        print("\n[Querying LLM API...]")
        answer = query_llm(question, api_key)
        
        # Step 3: Display the answer
        print("\n" + "=" * 60)
        print("ANSWER:")
        print("=" * 60)
        print(answer)
        print("=" * 60)

if __name__ == "__main__":
    main()