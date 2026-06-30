# Redrob Intelligent Candidate Discovery Challenge

This repository contains our high-performance, local-only candidate ranking system built for the Redrob Intelligent Candidate Discovery Challenge. The system is designed to rank 100,000 candidate profiles against a specific Job Description in **under 5 minutes** on a standard CPU with **16GB RAM**, operating entirely offline without any external API dependencies.

---

## Methodology: Two-Stage Pipeline

To meet the strict time and memory constraints of a CPU-only local environment, the architecture is split into a precomputed offline phase and a lightning-fast online phase:

### Phase 1: Offline Pre-computation
* **Embedding Generation**: We stream candidate profiles from the uncompressed `data/candidates.jsonl` dataset using generator-based chunking to maintain a minimal RAM footprint (<100MB).
* **Semantic Encoding**: Each candidate's current title, years of experience, core skills, and recent career history are combined into a standardized "Candidate Story" profile. This is encoded into a 384-dimensional vector using `sentence-transformers/all-MiniLM-L6-v2`, a highly optimized model for CPU inference.
* **Vector Indexing**: The generated embeddings are indexed incrementally into a **FAISS** (`faiss.IndexFlatL2`) structure. The resulting index and candidates ID mapping are saved to the `artifacts/` directory, allowing them to be loaded instantly (<1 second) during the ranking phase.

### Phase 2: Online Retrieval & Heuristic Re-ranking
* **Fast Retrieve Step**: The job description is encoded using the same model, and we query the FAISS index to retrieve the top 1,000 candidates with the highest semantic similarity.
* **Heuristic Scorer (`redrob_signals`)**: The retrieved subset is re-ranked using a custom heuristic formula that factors in crucial signals, including:
  * **Recruiter Response Rate**: Prioritizing responsive candidates.
  * **Activity Recency**: Boosting candidates with recent activity dates.
  * **Honeypot Evasion**: Filtering or penalizing invalid/spam submissions.
* **Efficient Reasoning Generation**: To meet strict latency limits, the `reasoning` column is generated dynamically using optimized Python f-strings mapping candidate score metrics. This avoids costly local LLM generation while maintaining rich, personalized candidate summaries.

---

## Setup Instructions

Set up a clean virtual environment and install the required dependencies:

```bash
# 1. Create a virtual environment
python -m venv venv

# 2. Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate

# 3. Install lightweight dependencies
pip install -r requirements.txt
```

---

## Reproduction Commands

Run the full evaluation pipeline using the following steps:

### Step 1: Precompute Embeddings and Index
Process the raw candidates data and create the offline FAISS vector index:
```bash
python precompute.py
```

### Step 2: Run the Ranking System
Load the precomputed artifacts, retrieve the top matches, apply heuristic re-ranking, and export the submission CSV:
```bash
python rank.py
```

### Step 3: Validate the Submission Format
Run the validation script to ensure the generated file conforms strictly to the submission guidelines:
```bash
python validate_submission.py team_hackathon.csv
```
