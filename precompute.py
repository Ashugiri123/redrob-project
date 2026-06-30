import os
import json
import time
import numpy as np
import faiss
import docx
from sentence_transformers import SentenceTransformer

# Paths
CANDIDATES_FILE = "data/candidates.jsonl"
JD_FILE = "data/job_description.docx"
INDEX_PATH = "artifacts/candidate_index.faiss"
IDS_PATH = "artifacts/candidate_ids.txt"
JD_EMBEDDING_PATH = "artifacts/jd_embedding.npy"

# Fallback Job Description
DEFAULT_JD = """
# Senior AI / Machine Learning Engineer
We are seeking a highly skilled Senior AI/ML Engineer to design, build, and deploy production-grade machine learning models and high-performance search or retrieval pipelines.

### Requirements:
- 5+ years of experience in AI, Machine Learning, or Natural Language Processing.
- Strong proficiency in Python, PyTorch, NumPy, and Scikit-learn.
- Experience with Vector Databases or Approximate Nearest Neighbor search (e.g., FAISS, Milvus, Qdrant).
- Experience working with LLMs, Sentence-Transformers, and fine-tuning embeddings.
- Solid understanding of local deployment constraints, CPU optimization, and memory management.
"""

def read_docx(path):
    """Reads and extracts all text content from paragraphs and tables in a docx file."""
    doc = docx.Document(path)
    text = []
    for para in doc.paragraphs:
        if para.text.strip():
            text.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                text.append(" ".join(row_text))
    return "\n".join(text)

def build_candidate_story(candidate, idx):
    """
    Extract key information from candidate dictionary and format into a unified profile story.
    Follows the Redrob Candidate Profile Schema structure.
    """
    # 1. Extract Candidate ID
    candidate_id = candidate.get("candidate_id", f"unknown_id_{idx}")

    # 2. Extract Profile details
    profile = candidate.get("profile", {})
    title = profile.get("current_title", "Unknown Title")
    experience = profile.get("years_of_experience", 0)
    headline = profile.get("headline", "")
    summary = profile.get("summary", "")

    # 3. Extract Skills
    skills_list = candidate.get("skills", [])
    skills_strs = []
    for s in skills_list:
        name = s.get("name")
        prof = s.get("proficiency")
        if name:
            if prof:
                skills_strs.append(f"{name} ({prof})")
            else:
                skills_strs.append(name)
    skills = ", ".join(skills_strs) if skills_strs else "None specified"

    # 4. Extract Career History (recent roles)
    history_list = candidate.get("career_history", [])
    history_strs = []
    for job in history_list[:3]:  # Top 3 recent jobs to keep story size reasonable
        job_title = job.get("title", "")
        comp = job.get("company", "")
        dur = job.get("duration_months")
        dur_str = f" for {dur} months" if dur else ""
        if job_title and comp:
            history_strs.append(f"{job_title} at {comp}{dur_str}")
    history = "; ".join(history_strs) if history_strs else "None specified"

    story = (
        f"Candidate Title: {title}. "
        f"Years of Experience: {experience}. "
        f"Headline: {headline}. "
        f"Summary: {summary}. "
        f"Skills: {skills}. "
        f"Career History: {history}."
    )
    return candidate_id, story

def run_precomputation():
    start_time = time.time()
    
    # Ensure artifacts directory exists
    os.makedirs("artifacts", exist_ok=True)
    
    # 1. Load SentenceTransformer model
    print("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
    model_start = time.time()
    model = SentenceTransformer('all-MiniLM-L6-v2')
    # Set to CPU explicitly
    model = model.to('cpu')
    print(f"Model loaded successfully on CPU in {time.time() - model_start:.2f} seconds.")
    
    # Determine embedding dimension
    dimension = model.get_embedding_dimension()
    print(f"Model embedding dimension: {dimension}")
    
    # 2. Process Job Description
    print("Processing job description...")
    if os.path.exists(JD_FILE):
        try:
            jd_text = read_docx(JD_FILE)
            print(f"Loaded Job Description from '{JD_FILE}' ({len(jd_text)} chars).")
        except Exception as e:
            print(f"Failed to read Job Description from '{JD_FILE}': {e}. Using fallback default.")
            jd_text = DEFAULT_JD
    else:
        print(f"'{JD_FILE}' not found. Using fallback default AI/ML Engineer Job Description.")
        jd_text = DEFAULT_JD
        
    jd_embedding = model.encode(jd_text, convert_to_numpy=True, show_progress_bar=False)
    np.save(JD_EMBEDDING_PATH, jd_embedding)
    print(f"Saved job description embedding to '{JD_EMBEDDING_PATH}'. Shape: {jd_embedding.shape}")

    # 3. Stream Candidates and Compute Embeddings in Batches
    if not os.path.exists(CANDIDATES_FILE):
        print(f"Error: Candidate file '{CANDIDATES_FILE}' not found.")
        print(f"Please place 'candidates.jsonl' in the data/ directory and run again.")
        return

    print(f"Starting to stream candidates from '{CANDIDATES_FILE}'...")
    
    # Initialize FAISS Index
    index = faiss.IndexFlatL2(dimension)
    
    batch_size = 2048
    current_batch_stories = []
    current_batch_ids = []
    
    total_processed = 0
    batch_num = 0
    
    # Open ID mapping file for writing
    with open(IDS_PATH, "w", encoding="utf-8") as ids_file:
        # Open the candidate JSONL stream
        with open(CANDIDATES_FILE, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                
                try:
                    candidate = json.loads(line)
                except Exception as e:
                    print(f"Skipping malformed JSON line {idx}: {e}")
                    continue
                
                candidate_id, story = build_candidate_story(candidate, idx)
                current_batch_stories.append(story)
                current_batch_ids.append(candidate_id)
                
                # Check if batch is full
                if len(current_batch_stories) == batch_size:
                    batch_num += 1
                    batch_start = time.time()
                    
                    # Generate embeddings
                    embeddings = model.encode(
                        current_batch_stories, 
                        batch_size=256, 
                        convert_to_numpy=True, 
                        show_progress_bar=False
                    )
                    
                    # Add to FAISS Index
                    index.add(embeddings.astype('float32'))
                    
                    # Save IDs to file
                    for cid in current_batch_ids:
                        ids_file.write(cid + "\n")
                    
                    total_processed += len(current_batch_stories)
                    print(f"Batch {batch_num}: Embedded and indexed {len(current_batch_stories)} candidates "
                          f"(Total: {total_processed:,}) in {time.time() - batch_start:.2f} seconds.")
                    
                    # Clear lists for next batch
                    current_batch_stories = []
                    current_batch_ids = []

            # Process remaining candidates in the final batch
            if current_batch_stories:
                batch_num += 1
                batch_start = time.time()
                embeddings = model.encode(
                    current_batch_stories, 
                    batch_size=256, 
                    convert_to_numpy=True, 
                    show_progress_bar=False
                )
                index.add(embeddings.astype('float32'))
                for cid in current_batch_ids:
                    ids_file.write(cid + "\n")
                total_processed += len(current_batch_stories)
                print(f"Batch {batch_num} (Final): Embedded and indexed {len(current_batch_stories)} candidates "
                      f"(Total: {total_processed:,}) in {time.time() - batch_start:.2f} seconds.")

    # 4. Save FAISS index
    print(f"Writing FAISS index to '{INDEX_PATH}'...")
    faiss.write_index(index, INDEX_PATH)
    print(f"Successfully saved FAISS index with {index.ntotal:,} vectors.")
    
    elapsed = time.time() - start_time
    print(f"\nPrecomputation finished successfully in {elapsed:.2f} seconds.")
    print(f"Processed and indexed {total_processed:,} candidates.")

if __name__ == "__main__":
    run_precomputation()
