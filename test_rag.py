"""
Automated Test Suite for Tabular Data RAG Chatbot with Groq.
"""

import os
import sys
import unittest
import pandas as pd
from dotenv import load_dotenv

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from src.ingestion import extract_text_from_tabular
from src.retrieval import VectorStoreManager
from src.llm import generate_answer

load_dotenv()


class TestTabularRAGPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.groq_api_key = os.getenv("GROQ_API_KEY")
        cls.source_name = "test_data.csv"
        cls.csv_path = os.path.join(current_dir, "data", cls.source_name)

        # Create dummy CSV data for testing
        os.makedirs(os.path.join(current_dir, "data"), exist_ok=True)
        dummy_data = {
            "Employee": ["Alice", "Bob", "Charlie"],
            "Department": ["Engineering", "HR", "Sales"],
            "Salary": [120000, 80000, 95000],
            "Probation Period (Days)": [90, 90, 60]
        }
        df = pd.DataFrame(dummy_data)
        df.to_csv(cls.csv_path, index=False)

        cls.chunks = extract_text_from_tabular(cls.csv_path, source_name=cls.source_name)

        # Initialize vector store with local embeddings
        cls.db_dir = os.path.join(current_dir, "test_chroma_db")
        cls.vector_store = VectorStoreManager(db_dir=cls.db_dir, collection_name="test_tabular_collection")
        cls.vector_store.ingest_chunks(cls.chunks, force_reindex=True)

    @classmethod
    def has_groq_key(cls) -> bool:
        return bool(cls.groq_api_key and cls.groq_api_key.strip() and "your_groq_api_key" not in cls.groq_api_key)

    def test_01_tabular_text_extraction(self):
        self.assertGreater(len(self.chunks), 0)
        self.assertEqual(len(self.chunks), 3) # 3 rows of data
        self.assertEqual(self.chunks[0]["metadata"]["row_number"], 1)
        self.assertIn("Employee: Alice", self.chunks[0]["text"])

    def test_02_text_chunking_metadata(self):
        for chunk in self.chunks:
            self.assertEqual(chunk["metadata"]["source"], self.source_name)
            self.assertIsInstance(chunk["metadata"]["row_number"], int)

    def test_03_direct_factual_question(self):
        if not self.has_groq_key():
            self.skipTest("GROQ_API_KEY not found.")

        query = "What is Alice's salary?"
        retrieved = self.vector_store.search_similar_chunks(query, top_k=2)
        answer, sources = generate_answer(query, retrieved, api_key=self.groq_api_key)

        print(f"\n[GROQ Test 1 Direct Factual]\nQ: {query}\nA: {answer}\nSources: {sources}")
        self.assertIn("120", answer)
        self.assertGreater(len(sources), 0)
        self.assertIn("Row 1", sources[0])

    def test_04_absent_fact_refusal(self):
        if not self.has_groq_key():
            self.skipTest("GROQ_API_KEY not found.")

        query = "What is the stock option vesting schedule?"
        retrieved = self.vector_store.search_similar_chunks(query, top_k=2)
        answer, sources = generate_answer(query, retrieved, api_key=self.groq_api_key)

        print(f"\n[GROQ Test Refusal]\nQ: {query}\nA: {answer}\nSources: {sources}")
        self.assertTrue(any(term in answer.lower() for term in ["not found", "no information", "not available", "could not be found", "does not contain", "unfortunately"]))

    def test_05_classify_intent(self):
        if not self.has_groq_key():
            self.skipTest("GROQ_API_KEY not found.")
        
        from src.llm import classify_query_intent
        
        chat_query = "hello there, how are you today?"
        data_query = "How many employees have salary > 90000?"
        
        chat_intent = classify_query_intent(chat_query, api_key=self.groq_api_key)
        data_intent = classify_query_intent(data_query, api_key=self.groq_api_key)
        
        print(f"\n[Classification Test]\nChat: '{chat_query}' -> {chat_intent}\nData: '{data_query}' -> {data_intent}")
        self.assertEqual(chat_intent, "general_chat")
        self.assertEqual(data_intent, "data_query")

    def test_06_generate_pandas_code(self):
        if not self.has_groq_key():
            self.skipTest("GROQ_API_KEY not found.")
            
        from src.llm import generate_pandas_code
        
        df = pd.read_csv(self.csv_path)
        query = "What is the average salary of employees?"
        code = generate_pandas_code(query, df, self.source_name, api_key=self.groq_api_key)
        
        print(f"\n[Pandas Code Gen Test]\nQ: {query}\nCode:\n{code}")
        self.assertIn("```python", code)
        self.assertIn("df", code)

    def test_07_execute_pandas_code(self):
        from src.llm import execute_pandas_code
        
        df = pd.read_csv(self.csv_path)
        
        # Test count code
        code_count = "```python\nresult = len(df[df['Department'] == 'Engineering'])\n```"
        res_count = execute_pandas_code(code_count, df)
        self.assertEqual(res_count, 1)
        
        # Test average code
        code_avg = "```python\nresult = df['Salary'].mean()\n```"
        res_avg = execute_pandas_code(code_avg, df)
        self.assertAlmostEqual(float(res_avg), 98333.33333333333, places=2)

    def test_08_aggregation_pandas_query(self):
        if not self.has_groq_key():
            self.skipTest("GROQ_API_KEY not found.")
            
        from src.llm import generate_pandas_code, execute_pandas_code, generate_pandas_answer
        
        df = pd.read_csv(self.csv_path)
        query = "How many employees make more than 90,000?"
        
        code = generate_pandas_code(query, df, self.source_name, api_key=self.groq_api_key)
        result = execute_pandas_code(code, df)
        answer = generate_pandas_answer(query, code, result, api_key=self.groq_api_key)
        
        print(f"\n[Pandas Aggregation Integration Test]\nQ: {query}\nResult: {result}\nAnswer: {answer}")
        
        # There are 2 employees (Alice: 120k, Charlie: 95k)
        self.assertEqual(int(result), 2)
        self.assertIn("2", answer)

    def test_09_pdf_extraction(self):
        from src.ingestion import extract_content_from_pdf
        pdf_path = os.path.join(current_dir, "data", "company_policy.pdf")
        if not os.path.exists(pdf_path):
            from generate_sample_pdf import generate_pdf
            generate_pdf()
            
        chunks, pdf_df = extract_content_from_pdf(pdf_path, "company_policy.pdf")
        print(f"\n[PDF Extraction Test]\nExtracted {len(chunks)} sliding-window chunks from PDF.")
        self.assertGreater(len(chunks), 0)
        self.assertEqual(chunks[0]["metadata"]["source"], "company_policy.pdf")
        self.assertIn("_p1_c1", chunks[0]["chunk_id"])
        self.assertIn("ACME GLOBAL SOLUTIONS", chunks[0]["text"])

    @classmethod
    def tearDownClass(cls):
        # Cleanup dummy csv
        if os.path.exists(cls.csv_path):
            os.remove(cls.csv_path)

if __name__ == "__main__":
    unittest.main(verbosity=2)
