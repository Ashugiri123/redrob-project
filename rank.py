import os
import json
import time
import csv
import numpy as np
import faiss

# Paths
CANDIDATES_FILE = "data/candidates.jsonl"
INDEX_PATH = "artifacts/candidate_index.faiss"
IDS_PATH = "artifacts/candidate_ids.txt"
JD_EMBEDDING_PATH = "artifacts/jd_embedding.npy"
OUTPUT_CSV = "team_hackathon.csv"

def extract_candidate_id(line):
    """
    Extracts candidate_id from a raw JSON line string without running json.loads().
    This operates in sub-microseconds, saving substantial parsing time over 100k lines.
    """
    try:
        start_idx = line.find('"candidate_id"')
        if start_idx == -1:
            return None
        colon_idx = line.find(':', start_idx)
        if colon_idx == -1:
            return None
        first_quote = line.find('"', colon_idx)
        if first_quote == -1:
            return None
        second_quote = line.find('"', first_quote + 1)
        if second_quote == -1:
            return None
        return line[first_quote + 1:second_quote]
    except Exception:
        return None

def run_ranking():
    start_time = time.time()
    
    # 1. Load Artifacts
    print("Loading ranking artifacts...")
    artifacts_start = time.time()
    
    if not os.path.exists(JD_EMBEDDING_PATH):
        print(f"Error: JD embedding file '{JD_EMBEDDING_PATH}' not found.")
        return
    if not os.path.exists(INDEX_PATH):
        print(f"Error: FAISS index file '{INDEX_PATH}' not found.")
        return
    if not os.path.exists(IDS_PATH):
        print(f"Error: Candidate IDs file '{IDS_PATH}' not found.")
        return
        
    jd_embedding = np.load(JD_EMBEDDING_PATH)
    index = faiss.read_index(INDEX_PATH)
    
    with open(IDS_PATH, "r", encoding="utf-8") as f:
        candidate_ids = [line.strip() for line in f]
        
    print(f"Loaded all artifacts in {time.time() - artifacts_start:.2f} seconds.")
    print(f"FAISS Index total vectors: {index.ntotal:,}")
    print(f"Candidate IDs mapped: {len(candidate_ids):,}")

    # 2. Fast Retrieval
    print("Querying FAISS index for top 1,000 candidates...")
    retrieval_start = time.time()
    
    # Reshape JD embedding to (1, dimension) for FAISS
    jd_vector = jd_embedding.reshape(1, -1).astype("float32")
    distances, indices = index.search(jd_vector, 1000)
    
    distances = distances[0]
    indices = indices[0]
    
    # Create lookup map for retrieved indices to their raw distance and rank order
    top_ids_info = {}
    for rank_idx, idx in enumerate(indices):
        if idx < len(candidate_ids):
            cid = candidate_ids[idx]
            top_ids_info[cid] = {
                "distance": float(distances[rank_idx]),
                "faiss_rank": rank_idx
            }
            
    print(f"Retrieved top 1,000 closest candidates in {time.time() - retrieval_start:.4f} seconds.")

    # 3. Stream Candidates & Retrieve Full Profiles
    print("Streaming candidate profiles to retrieve full details...")
    stream_start = time.time()
    
    retrieved_candidates = {}
    
    if not os.path.exists(CANDIDATES_FILE):
        print(f"Error: Candidate profile file '{CANDIDATES_FILE}' not found.")
        return
        
    with open(CANDIDATES_FILE, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            
            # Sub-microsecond ID extraction
            cid = extract_candidate_id(line)
            if cid and cid in top_ids_info:
                try:
                    retrieved_candidates[cid] = json.loads(line)
                except Exception as e:
                    print(f"Error parsing candidate JSON line {idx}: {e}")
                    
    print(f"Streamed and parsed candidate details in {time.time() - stream_start:.2f} seconds.")
    print(f"Found and loaded profile details for {len(retrieved_candidates)} / 1,000 target candidates.")

    # 4. Heuristic Scoring (The "Recruiter Brain")
    print("Applying heuristic scoring filters...")
    scoring_start = time.time()
    
    # Extract distances of the retrieved subset to perform min-max normalization
    retrieved_dists = [top_ids_info[cid]["distance"] for cid in retrieved_candidates]
    if not retrieved_dists:
        print("Error: No candidates matching the retrieved IDs were found.")
        return
        
    min_dist = min(retrieved_dists)
    max_dist = max(retrieved_dists)
    dist_range = max_dist - min_dist if max_dist != min_dist else 1.0
    
    scored_candidates = []
    
    for cid, cand in retrieved_candidates.items():
        info = top_ids_info[cid]
        raw_dist = info["distance"]
        
        # A. Base Similarity Score (min-max normalized: 1.0 = best match, 0.0 = worst among top 1000)
        base_sim = 1.0 - ((raw_dist - min_dist) / dist_range) if max_dist != min_dist else 1.0
        
        # B. Behavior Multiplier
        signals = cand.get("redrob_signals", {})
        response_rate = signals.get("recruiter_response_rate", 0.5)
        # Default to 0.5 if response_rate is None or missing
        if response_rate is None:
            response_rate = 0.5
            
        score = base_sim * response_rate
        
        # C. Experience Rule
        profile = cand.get("profile", {})
        experience = profile.get("years_of_experience", 0)
        if experience is None:
            experience = 0
            
        exp_multiplier = 1.0
        if 5 <= experience <= 9:
            exp_multiplier = 1.2
        elif experience < 5:
            exp_multiplier = 0.8
            
        score *= exp_multiplier
        
        # D. Honeypot Trap Evasion
        skills = cand.get("skills", [])
        expert_skills_count = sum(1 for s in skills if s.get("proficiency") == "expert")
        
        honeypot_flag = False
        if expert_skills_count > 10 and experience < 2:
            score *= 0.01
            honeypot_flag = True
            
        scored_candidates.append({
            "candidate_id": cid,
            "base_similarity": base_sim,
            "response_rate": response_rate,
            "experience": experience,
            "expert_skills_count": expert_skills_count,
            "honeypot_flag": honeypot_flag,
            "final_score": score,
            "candidate_data": cand
        })
        
    # Sort by final_score descending, and candidate_id ascending (for deterministic tie-breaking)
    scored_candidates.sort(key=lambda x: (-x["final_score"], x["candidate_id"]))
    print(f"Scored and sorted candidates in {time.time() - scoring_start:.4f} seconds.")

    # 5/6. Generate Reasoning and Export to CSV
    print(f"Generating reasoning and exporting top 100 to '{OUTPUT_CSV}'...")
    export_start = time.time()
    
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        # Header
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        # Write exactly top 100 (or up to len if less)
        for i, item in enumerate(scored_candidates[:100]):
            rank = i + 1
            cid = item["candidate_id"]
            final_score = item["final_score"]
            base_sim = item["base_similarity"]
            experience = item["experience"]
            response_rate = item["response_rate"]
            
            # Pull profile info for rich reasoning text
            cand_data = item["candidate_data"]
            profile = cand_data.get("profile", {})
            title = profile.get("current_title", "Specialist").strip()
            
            # Select top expert or advanced skills
            skills = cand_data.get("skills", [])
            expert_skills = [s.get("name") for s in skills if s.get("proficiency") == "expert"]
            if not expert_skills:
                expert_skills = [s.get("name") for s in skills if s.get("proficiency") == "advanced"]
            top_skills_str = ", ".join(expert_skills[:3]) if expert_skills else "relevant skills"
            
            # Construct a descriptive, custom 1-2 sentence reasoning string
            reasoning = (
                f"Ranked #{rank} ({title}). Strong semantic match (base similarity: {base_sim:.2f}) "
                f"with {experience:.1f} YOE, demonstrating expert proficiency in {top_skills_str}. "
                f"High engagement signal with a {response_rate * 100:.1f}% recruiter response rate."
            )
            
            writer.writerow([cid, rank, round(final_score, 6), reasoning])
            
    print(f"Successfully exported top 100 matches in {time.time() - export_start:.2f} seconds.")
    
    total_elapsed = time.time() - start_time
    print(f"\nRanking process finished successfully in {total_elapsed:.2f} seconds.")

if __name__ == "__main__":
    run_ranking()
