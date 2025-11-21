"""
LLM Question-Answering Web GUI Application
Part B: Flask-based Web Interface
"""

from flask import Flask, render_template, request, jsonify
import os
import string
from openai import OpenAI

app = Flask(__name__)

def preprocess_question(question):
    """
    Preprocess the user's question
    """
    question_lower = question.lower()
    question_clean = ' '.join(question_lower.split())
    tokens = question_clean.split()
    
    tokens_cleaned = []
    for token in tokens:
        cleaned = token.rstrip(string.punctuation.replace('?', ''))
        if cleaned:
            tokens_cleaned.append(cleaned)
    
    processed_question = ' '.join(tokens_cleaned)
    
    return {
        'original': question,
        'processed': processed_question,
        'tokens': tokens_cleaned
    }

def query_llm(question):
    """
    Query the LLM API and return response
    """
    try:
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            return "Error: OPENAI_API_KEY environment variable not set"
        
        client = OpenAI(api_key=api_key)
        
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions accurately and concisely."},
                {"role": "user", "content": f"Please answer the following question concisely and accurately:\n\n{question}"}
            ],
            max_tokens=500,
            temperature=0.7
        )
        
        answer = response.choices[0].message.content.strip()
        return answer
    
    except Exception as e:
        return f"Error: {str(e)}"

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask_question():
    """Handle question submission"""
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({'error': 'Please enter a question'}), 400
        
        # Preprocess question
        preprocessing_result = preprocess_question(question)
        
        # Query LLM
        answer = query_llm(question)
        
        # Return results
        return jsonify({
            'original_question': preprocessing_result['original'],
            'processed_question': preprocessing_result['processed'],
            'tokens': preprocessing_result['tokens'],
            'answer': answer
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # For local development
    app.run(debug=True, host='0.0.0.0', port=5000)