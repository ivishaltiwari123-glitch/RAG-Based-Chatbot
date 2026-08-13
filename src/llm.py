"""
LLM Answer Generation & Source Formatting Module for Groq Tabular RAG Chatbot.
"""

import os
import re
from typing import List, Dict, Any, Tuple
import groq
from dotenv import load_dotenv

load_dotenv()

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
NOT_FOUND_MESSAGE = "The requested information could not be found in the provided dataset."

SYSTEM_PROMPT = """You are an intelligent, helpful data assistant. 

Your goal is to answer the user's question accurately using the provided data context as your primary source of truth.

GUIDELINES:
1. Ground your answers primarily in the provided data rows.
2. You are allowed to perform logical reasoning, calculations, summarization, and formatting based on the data.
3. Be helpful and adaptive: if the data partially answers the question, share what is available and clarify what details are missing.
4. Do not invent contradictory facts or fake data not supported by the context.
5. Answer naturally, clearly, and concisely.
"""


def format_sources(context_chunks: List[Dict[str, Any]]) -> List[str]:
    """Extracts and deduplicates source citations from retrieved context chunks."""
    seen_sources = set()
    formatted_sources = []

    for chunk in context_chunks:
        meta = chunk.get("metadata", {})
        source_file = meta.get("source", "Dataset")
        row_num = meta.get("row_number", "Unknown")

        citation_key = (source_file, row_num)
        if citation_key not in seen_sources:
            seen_sources.add(citation_key)
            formatted_sources.append(f"{source_file} — Row {row_num}")

    return formatted_sources


def build_user_prompt(query: str, context_chunks: List[Dict[str, Any]], max_chunks: int = 5) -> str:
    """Combines user question and retrieved data rows into a formatted LLM prompt."""
    context_str = ""
    selected_chunks = context_chunks[:max_chunks] if context_chunks else []
    for idx, chunk in enumerate(selected_chunks, 1):
        meta = chunk.get("metadata", {})
        source = meta.get("source", "Dataset")
        row = meta.get("row_number", meta.get("page_number", "Unknown"))
        text = chunk.get("text", "").strip()
        context_str += f"--- Data Block {idx} [Source: {source}, Page/Row: {row}] ---\n{text}\n\n"

    return f"""DATA CONTEXT:
{context_str}

USER QUESTION:
{query}

ANSWER:"""


def generate_answer(
    query: str,
    context_chunks: List[Dict[str, Any]],
    model: str = DEFAULT_GROQ_MODEL,
    api_key: str = None
) -> Tuple[str, List[str]]:
    """
    Generates a grounded answer from Groq API based on retrieved context chunks.
    """
    if not query or not query.strip():
        return ("Please provide a valid question.", [])

    if not context_chunks:
        return (NOT_FOUND_MESSAGE, [])

    # Cap context to top 5 most relevant chunks to keep token size safely below Groq TPM limits (<2000 tokens)
    selected_chunks = context_chunks[:5]
    sources = format_sources(selected_chunks)
    user_prompt = build_user_prompt(query, selected_chunks, max_chunks=5)

    key = api_key or os.getenv("GROQ_API_KEY")
    if not key or key.strip() == "" or "your_groq_api_key" in key:
        raise ValueError("Groq API Key missing. Set GROQ_API_KEY in .env file or UI sidebar.")
    
    client = groq.Groq(api_key=key.strip())

    models_to_try = [model, "llama-3.1-8b-instant", "gemma2-9b-it"]
    seen = set()
    unique_models = []
    for m in models_to_try:
        if m not in seen:
            seen.add(m)
            unique_models.append(m)
            
    last_err = None
    for m in unique_models:
        try:
            response = client.chat.completions.create(
                model=m,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=600
            )
            answer = response.choices[0].message.content.strip()
            return (answer, sources)
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            if "429" in str(e) or "413" in str(e) or "rate_limit" in err_str or "too large" in err_str:
                continue
            break

    raise RuntimeError(f"Groq API Error: {str(last_err)}")


def classify_query_intent(query: str, api_key: str = None) -> str:
    """
    Classifies the user query as 'general_chat' or 'data_query'.
    """
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key or key.strip() == "" or "your_groq_api_key" in key:
        return "data_query"
    
    client = groq.Groq(api_key=key.strip())
    
    prompt = f"""You are an assistant routing system.
Classify the user's query into one of two categories:
1. "general_chat": Conversational greetings, farewells, off-topic chat, or questions unrelated to the dataset (e.g. "hello", "hi", "how are you", "what is your name", "what is 2+2").
2. "data_query": Any question that queries, asks for information about, or requires looking up/analyzing data from the dataset (e.g. "how many female students", "what is Bob's score", "who got the highest score", "list the employees in sales").

Return ONLY one of the words: "general_chat" or "data_query". Do not include any other text or punctuation.

User Query: "{query}"
Classification:"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=5
        )
        result = response.choices[0].message.content.strip().lower()
        if "general" in result:
            return "general_chat"
        return "data_query"
    except Exception as e:
        # Fallback if 8b-instant rate limit hits on classification
        try:
            response = client.chat.completions.create(
                model="gemma2-9b-it",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=5
            )
            result = response.choices[0].message.content.strip().lower()
            if "general" in result:
                return "general_chat"
            return "data_query"
        except Exception:
            return "data_query"


def generate_pandas_code(
    query: str,
    df: Any,
    filename: str,
    model: str = DEFAULT_GROQ_MODEL,
    api_key: str = None
) -> str:
    """
    Generates a Python pandas code snippet to query the dataframe based on the user's request.
    """
    import pandas as pd
    import numpy as np
    
    columns_info = ""
    # Cap column info for wide datasets to save tokens
    for col in list(df.columns)[:40]:
        dtype = str(df[col].dtype)
        try:
            # Just take top 3 unique values
            unique_vals = list(df[col].dropna().unique()[:3])
        except Exception:
            unique_vals = []
        columns_info += f"- {col} ({dtype}). Example values: {unique_vals}\n"
    if len(df.columns) > 40:
        columns_info += f"... and {len(df.columns) - 40} more columns.\n"
        
    # Shrink sample rows
    sample_rows = df.head(1).to_string()
    
    prompt = f"""You are an expert python data analyst assistant.
You have access to a pandas DataFrame named `df` loaded from the dataset file '{filename}'.

Here is the schema of the DataFrame:
- Columns, types, and example values:
{columns_info}

- Sample Rows (head):
{sample_rows}

Your task is to write a short, single-purpose Python code snippet to answer the user's question: "{query}".

CRITICAL GUIDELINES:
1. Write ONLY python code inside a single ```python ``` code block. Do NOT write any conversational explanation before or after.
2. The code must do all calculations and store the final answer in a variable named `result`.
3. If the user wants a count or aggregation, compute the final number/value and assign it to `result` (e.g. `result = len(df[df['Gender'] == 'Female'])` or `result = df['Salary'].mean()`).
4. Avoid using complex code. Keep it simple, safe, and correct. Do not use double underscores (like `__import__` or `__builtins__`).
5. Only reference the DataFrame as `df`. Do not load it yourself.
6. Make sure to perform string matches in a case-insensitive or robust way (e.g. using `.str.lower()` or `.str.contains()`) if needed, as user inputs might not match case exactly.
7. If the answer cannot be computed or the information is not present, set `result = "The requested information could not be found in the dataset."`.

Generate the Python code:
"""

    key = api_key or os.getenv("GROQ_API_KEY")
    if not key or key.strip() == "" or "your_groq_api_key" in key:
        raise ValueError("Groq API Key missing.")
        
    client = groq.Groq(api_key=key.strip())
    
    models_to_try = []
    for m in [model, "llama-3.1-8b-instant", "gemma2-9b-it"]:
        if m not in models_to_try:
            models_to_try.append(m)
            
    last_err = None
    for m in models_to_try:
        try:
            response = client.chat.completions.create(
                model=m,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=300
            )
            code_content = response.choices[0].message.content.strip()
            return code_content
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            if "429" in str(e) or "413" in str(e) or "rate_limit" in err_str or "too large" in err_str:
                continue
            break

    raise RuntimeError(f"Groq API Error: {str(last_err)}")


def execute_pandas_code(code: str, df: Any) -> Any:
    """
    Safely executes the LLM-generated Python pandas code against the given dataframe.
    Returns the value stored in the `result` variable.
    """
    import pandas as pd
    import numpy as np

    cleaned_code = code
    if "```python" in code:
        match = re.search(r"```python\s*(.*?)\s*```", code, re.DOTALL)
        if match:
            cleaned_code = match.group(1)
    elif "```" in code:
        match = re.search(r"```\s*(.*?)\s*```", code, re.DOTALL)
        if match:
            cleaned_code = match.group(1)
            
    cleaned_code = cleaned_code.strip()

    # Define a restricted execution namespace
    exec_globals = {
        "pd": pd,
        "np": np,
        "__builtins__": __builtins__
    }
    exec_locals = {
        "df": df,
        "result": None
    }
    
    # Simple safety checks on code string
    forbidden_tokens = ["__", "import ", "eval", "exec", "open", "os.", "sys.", "subprocess"]
    for token in forbidden_tokens:
        if token in cleaned_code:
            raise ValueError(f"Security Policy: Execution aborted due to blocked token: '{token}'")

    try:
        # Run code in a restricted scope
        exec(cleaned_code, exec_globals, exec_locals)
        return exec_locals.get("result")
    except Exception as e:
        raise RuntimeError(f"Python Execution Error: {str(e)}\nExecuted Code:\n{cleaned_code}")


def generate_pandas_answer(
    query: str,
    code: str,
    result: Any,
    model: str = DEFAULT_GROQ_MODEL,
    api_key: str = None
) -> str:
    """
    Generates a natural language response based on the original query and the code execution result.
    """
    prompt = f"""You are an intelligent data assistant.
A user asked the following question about a dataset:
"{query}"

The system ran this Python pandas code to find the answer:
```python
{code}
```

The execution produced this result:
{result}

Please formulate a helpful, natural, and precise response to the user's question based on the result. 
GUIDELINES:
1. Explain the answer clearly, using the numeric or text values from the result.
2. If the result is empty or indicates no information was found, state: "The requested information could not be found in the dataset."
3. Keep the response concise, clear, and direct.
"""

    key = api_key or os.getenv("GROQ_API_KEY")
    if not key or key.strip() == "" or "your_groq_api_key" in key:
        raise ValueError("Groq API Key missing.")
        
    client = groq.Groq(api_key=key.strip())
    
    models_to_try = []
    for m in [model, "llama-3.1-8b-instant", "gemma2-9b-it"]:
        if m not in models_to_try:
            models_to_try.append(m)
            
    last_err = None
    for m in models_to_try:
        try:
            response = client.chat.completions.create(
                model=m,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=400
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            if "429" in str(e) or "413" in str(e) or "rate_limit" in err_str or "too large" in err_str:
                continue
            break

    raise RuntimeError(f"Groq API Error: {str(last_err)}")
