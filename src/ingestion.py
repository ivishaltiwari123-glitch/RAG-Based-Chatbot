import os
import pandas as pd
import pymupdf
from typing import List, Dict, Any, Tuple, Optional

def extract_text_from_tabular(file_path: str, source_name: str) -> List[Dict[str, Any]]:
    """
    Extracts text row by row from a CSV or Excel file using pandas.

    Args:
        file_path: Absolute or relative path to the data file.
        source_name: Name of the source file.

    Returns:
        List of dicts containing 'chunk_id', 'text', and 'metadata'.
        Each row is considered a chunk.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a supported format or empty.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at path: {file_path}")

    lower_path = file_path.lower()
    try:
        if lower_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif lower_path.endswith('.xlsx') or lower_path.endswith('.xls'):
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path}. Please use CSV or Excel.")
    except Exception as e:
        raise ValueError(f"Failed to read data file '{file_path}'. Details: {str(e)}")

    if df.empty:
        raise ValueError(f"Data file '{file_path}' is empty.")

    chunks = []
    # Fill NaN values with empty string for clean formatting
    df = df.fillna("")
    
    columns = df.columns.tolist()

    for idx, row in df.iterrows():
        # Row index 1-based for human readability
        row_number = int(idx) + 1
        
        # Format the row into a readable text block for the LLM
        row_text_parts = []
        for col in columns:
            val = str(row[col]).strip()
            if val: # Only include if it has a value
                row_text_parts.append(f"{col}: {val}")
                
        text = " | ".join(row_text_parts)
        
        if not text:
            continue
            
        chunk_id = f"{source_name}_row_{row_number}"
        
        chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "metadata": {
                "source": source_name,
                "row_number": row_number,
                "chunk_id": chunk_id,
            }
        })

    if not chunks:
        raise ValueError(f"Data file '{file_path}' contains no valid rows with data.")

    return chunks


def chunk_text_sliding_window(
    text: str,
    source_name: str,
    page_num: int,
    max_chunk_size: int = 1000,
    overlap_paragraphs: int = 1
) -> List[Dict[str, Any]]:
    """
    Splits page text into clean, paragraph-aware chunks preserving full sentences and numbers
    by un-wrapping visual line breaks.
    """
    text = text.strip()
    if not text:
        return []

    # Normalize line breaks and split into true paragraphs (double newlines or sections)
    normalized_text = text.replace('\r\n', '\n')
    
    # Split by double newlines or single newlines if no double newlines exist
    if '\n\n' in normalized_text:
        raw_paras = [p.strip() for p in normalized_text.split('\n\n') if p.strip()]
    else:
        raw_paras = [normalized_text]

    # For each paragraph, un-wrap visual line breaks into clean continuous text
    paragraphs = [" ".join([line.strip() for line in p.splitlines() if line.strip()]) for p in raw_paras]

    chunks = []
    current_chunk = []
    current_length = 0
    sub_id = 1

    for p in paragraphs:
        if current_length + len(p) > max_chunk_size and current_chunk:
            chunk_str = "\n\n".join(current_chunk).strip()
            cid = f"{source_name}_p{page_num}_c{sub_id}"
            chunks.append({
                "chunk_id": cid,
                "text": chunk_str,
                "metadata": {
                    "source": source_name,
                    "page_number": page_num,
                    "row_number": page_num,
                    "chunk_id": cid,
                }
            })
            sub_id += 1
            current_chunk = current_chunk[-overlap_paragraphs:] if overlap_paragraphs < len(current_chunk) else []
            current_length = sum(len(x) for x in current_chunk)

        current_chunk.append(p)
        current_length += len(p)

    if current_chunk:
        chunk_str = "\n\n".join(current_chunk).strip()
        cid = f"{source_name}_p{page_num}_c{sub_id}"
        chunks.append({
            "chunk_id": cid,
            "text": chunk_str,
            "metadata": {
                "source": source_name,
                "page_number": page_num,
                "row_number": page_num,
                "chunk_id": cid,
            }
        })

    return chunks


def extract_content_from_pdf(file_path: str, source_name: str) -> Tuple[List[Dict[str, Any]], Optional[pd.DataFrame]]:
    """
    Extracts text chunks using sliding-window chunking and embedded tables from a PDF document using PyMuPDF.

    Args:
        file_path: Path to the PDF file.
        source_name: Name of the source file.

    Returns:
        A tuple of (chunks, optional_dataframe):
        - List of dicts containing 'chunk_id', 'text', and 'metadata' (for Vector DB).
        - Optional pandas DataFrame if valid embedded tables were found.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found at path: {file_path}")

    doc = pymupdf.open(file_path)
    chunks = []
    extracted_dfs = []

    for page_num, page in enumerate(doc, 1):
        # 1. Extract text paragraphs with sliding window chunking
        page_text = page.get_text("text").strip()
        if page_text:
            page_chunks = chunk_text_sliding_window(
                text=page_text,
                source_name=source_name,
                page_num=page_num,
                max_chunk_size=1000,
                overlap_paragraphs=1
            )
            chunks.extend(page_chunks)

        # 2. Extract real embedded numerical/grid tables (ignore 1x1 boxes)
        try:
            tabs = page.find_tables()
            for tab in tabs:
                df_tab = tab.to_pandas()
                if not df_tab.empty and len(df_tab.columns) > 1 and len(df_tab) > 1:
                    extracted_dfs.append(df_tab)
        except Exception:
            pass

    doc.close()

    if not chunks and not extracted_dfs:
        raise ValueError(f"PDF file '{file_path}' contains no readable text or tables.")

    combined_df = None
    if extracted_dfs:
        try:
            combined_df = pd.concat(extracted_dfs, ignore_index=True)
        except Exception:
            combined_df = extracted_dfs[0]

    return chunks, combined_df

