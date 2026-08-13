"""
Streamlit Web Application for Tabular Data RAG Chatbot.

Supports Groq API (llama-3.3-70b-versatile, llama-3.1-8b-instant).
Uses fast local embeddings for vector search.
"""

import os
import sys
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Ensure project src directory is in Python path for clean imports
current_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(current_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

from src.ingestion import extract_text_from_tabular, extract_content_from_pdf
from src.retrieval import VectorStoreManager
from src.llm import (
    generate_answer, 
    classify_query_intent, 
    generate_pandas_code, 
    execute_pandas_code, 
    generate_pandas_answer
)

load_dotenv()

st.set_page_config(
    page_title="Tabular Data Assistant (Groq RAG)",
    page_icon="📊",
    layout="wide"
)

GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"]


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_dataset" not in st.session_state:
        st.session_state.current_dataset = None
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStoreManager()
    if "ingested_count" not in st.session_state:
        st.session_state.ingested_count = 0
    if "df" not in st.session_state:
        st.session_state.df = None
    if "df_name" not in st.session_state:
        st.session_state.df_name = None


def main():
    init_session_state()

    st.title("📊 Tabular Data Assistant (Groq RAG)")
    st.markdown("Ask questions grounded **only** in your Kaggle CSV/Excel datasets powered by ultra-fast Groq LLMs.")

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Settings")
        
        env_key = os.getenv("GROQ_API_KEY", "")
        key_label = "Groq API Key (gsk_...)"
        placeholder = "Paste your Groq API key (gsk_...)"

        api_key_input = st.text_input(
            key_label,
            type="password",
            value=env_key if "your_" not in env_key else "",
            placeholder=placeholder,
            help="Enter your Groq API key."
        )
        api_key = api_key_input.strip() if api_key_input.strip() else env_key

        selected_model = st.selectbox("LLM Model", GROQ_MODELS, index=0)
        top_k = st.slider("Top-K Retrieved Rows", min_value=1, max_value=25, value=10)

        st.divider()

        # Document Selection & Upload
        st.subheader("📁 Dataset Management")
        data_dir = os.path.join(project_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        
        existing_datasets = [f for f in os.listdir(data_dir) if f.lower().endswith((".csv", ".xlsx", ".xls", ".pdf"))]
        
        uploaded_file = st.file_uploader("Upload new Dataset / PDF Document", type=["csv", "xlsx", "xls", "pdf"])
        if uploaded_file is not None:
            save_path = os.path.join(data_dir, uploaded_file.name)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"Uploaded: {uploaded_file.name}")
            if uploaded_file.name not in existing_datasets:
                existing_datasets.append(uploaded_file.name)

        selected_dataset = None
        if existing_datasets:
            selected_dataset = st.selectbox("Select Active Dataset", existing_datasets, index=0)
        else:
            st.warning("No dataset found in data/ directory. Upload a CSV/Excel file to begin.")

        reindex_button = st.button("🔄 Force Re-index Dataset")

        st.divider()
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

    # Process Document Ingestion
    dataset_status = "Not Ready"
    chunk_count = 0
    
    can_process = bool(selected_dataset)

    if can_process:
        dataset_path = os.path.join(data_dir, selected_dataset)
        try:
            vector_store: VectorStoreManager = st.session_state.vector_store
            already_ingested = vector_store.is_document_ingested(selected_dataset)
            
            # Cache DataFrame in session state if applicable
            if st.session_state.df is None or st.session_state.df_name != selected_dataset:
                with st.spinner(f"Loading document/dataset..."):
                    if selected_dataset.lower().endswith('.csv'):
                        st.session_state.df = pd.read_csv(dataset_path)
                        st.session_state.df_name = selected_dataset
                    elif selected_dataset.lower().endswith(('.xlsx', '.xls')):
                        st.session_state.df = pd.read_excel(dataset_path)
                        st.session_state.df_name = selected_dataset
                    elif selected_dataset.lower().endswith('.pdf'):
                        _, pdf_df = extract_content_from_pdf(dataset_path, source_name=selected_dataset)
                        st.session_state.df = pdf_df
                        st.session_state.df_name = selected_dataset

            if not already_ingested or reindex_button:
                with st.spinner(f"Reading and indexing {selected_dataset}..."):
                    if selected_dataset.lower().endswith('.pdf'):
                        chunks, pdf_df = extract_content_from_pdf(dataset_path, source_name=selected_dataset)
                        if pdf_df is not None:
                            st.session_state.df = pdf_df
                            st.session_state.df_name = selected_dataset
                    else:
                        chunks = extract_text_from_tabular(dataset_path, source_name=selected_dataset)

                    chunk_count = vector_store.ingest_chunks(
                        chunks, force_reindex=reindex_button
                    )
                    dataset_status = "Ready (Just Indexed)"
            else:
                chunk_count = vector_store.get_document_chunk_count(selected_dataset)
                dataset_status = "Ready (Loaded from DB)"
                
            st.session_state.current_dataset = selected_dataset
            st.session_state.ingested_count = chunk_count

        except Exception as e:
            st.error(f"Error processing dataset '{selected_dataset}': {str(e)}")
            dataset_status = "Error"

    # Status Header
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Provider", "Groq")
    with col2:
        st.metric("Active Dataset", selected_dataset or "None")
    with col3:
        st.metric("Status", dataset_status)
    with col4:
        st.metric("Indexed Rows", st.session_state.ingested_count)

    st.divider()

    # Prompt user for API key if missing
    is_key_valid = bool(api_key and "your_" not in api_key)
    if not is_key_valid:
        st.info(f"⚠️ Please enter a valid **Groq API Key** in the left sidebar to start asking questions.")

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if "code" in msg and msg["code"]:
                with st.expander("🔍 View generated query code"):
                    st.code(msg["code"], language="python")
                    if "result" in msg and msg["result"] is not None:
                        st.write("Execution Result:")
                        st.code(str(msg["result"]))
            if "sources" in msg and msg["sources"]:
                st.caption(f"**Sources:** {', '.join(msg['sources'])}")

    # Chat Input Handler
    if user_query := st.chat_input("Ask a question about the dataset..."):
        if not selected_dataset:
            st.warning("Please select or upload a dataset first.")
            return

        if not is_key_valid:
            st.error(f"Please provide a valid Groq API key in the sidebar.")
            return

        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner(f"Analyzing query & generating answer..."):
                try:
                    # Classify user query intent
                    intent = classify_query_intent(query=user_query, api_key=api_key)
                    
                    answer = None
                    sources = []
                    code_executed = None
                    exec_result = None
                    
                    is_pdf_file = selected_dataset.lower().endswith('.pdf')

                    if intent == "general_chat":
                        # Handle conversational query
                        import groq
                        client = groq.Groq(api_key=api_key.strip())
                        response = client.chat.completions.create(
                            model=selected_model,
                            messages=[
                                {"role": "system", "content": "You are a friendly data assistant chatbot. You help users understand and query datasets."},
                                {"role": "user", "content": user_query}
                            ],
                            temperature=0.7,
                            max_tokens=400
                        )
                        answer = response.choices[0].message.content.strip()
                    else:
                        # Attempt Pandas Code Execution
                        df = st.session_state.df
                        # For PDF files, ONLY attempt Pandas execution if valid tabular data exists AND query asks for table/matrix math
                        should_use_pandas = (df is not None) and (not is_pdf_file or any(k in user_query.lower() for k in ["table", "calculate", "average", "sum", "count", "how many", "max", "min"]))

                        if should_use_pandas:
                            try:
                                with st.status("Querying Data...", expanded=True) as status_box:
                                    status_box.update(label="Generating Python query code...", state="running")
                                    code = generate_pandas_code(
                                        query=user_query,
                                        df=df,
                                        filename=selected_dataset,
                                        model=selected_model,
                                        api_key=api_key
                                    )
                                    code_executed = code
                                    
                                    status_box.update(label="Executing query code on dataset...", state="running")
                                    result = execute_pandas_code(code, df)
                                    exec_result = result
                                    
                                    status_box.update(label="Synthesizing final answer...", state="running")
                                    candidate_answer = generate_pandas_answer(
                                        query=user_query,
                                        code=code,
                                        result=result,
                                        model=selected_model,
                                        api_key=api_key
                                    )
                                    
                                    # Fall back to Vector RAG if pandas code found no relevant table data
                                    if result is not None and "could not be found" not in str(result).lower() and "could not be found" not in candidate_answer.lower():
                                        answer = candidate_answer
                                        status_box.update(label="Query successful!", state="complete", expanded=False)
                                    else:
                                        status_box.update(label="Table search inconclusive. Falling back to Text Vector RAG...", state="running")
                                        code_executed = None
                                        exec_result = None
                            except Exception as exec_err:
                                intent = "vector_fallback"

                        # Fallback to vector store RAG if pandas execution was skipped or found no data
                        if answer is None:
                            vector_store: VectorStoreManager = st.session_state.vector_store
                            relevant_chunks = vector_store.search_similar_chunks(
                                query=user_query,
                                top_k=top_k,
                                source_filter=selected_dataset
                            )
                            answer, sources = generate_answer(
                                query=user_query,
                                context_chunks=relevant_chunks,
                                model=selected_model,
                                api_key=api_key
                            )

                    # Display outputs
                    if code_executed:
                        with st.expander("🔍 View generated query code"):
                            st.code(code_executed, language="python")
                            if exec_result is not None:
                                st.write("Execution Result:")
                                st.code(str(exec_result))
                                
                    st.write(answer)
                    if sources:
                        st.caption(f"**Sources:** {', '.join(sources)}")
                        
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "code": code_executed,
                        "result": exec_result
                    })

                except Exception as e:
                    err_msg = f"An error occurred: {str(e)}"
                    st.error(err_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": err_msg,
                        "sources": []
                    })


if __name__ == "__main__":
    main()
