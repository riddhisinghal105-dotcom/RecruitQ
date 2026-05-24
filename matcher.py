from sklearn.metrics.pairwise import cosine_similarity

def compute_similarity(jd_embedding, resume_embedding):
    jd = jd_embedding.reshape(1, -1)
    resume = resume_embedding.reshape(1, -1)
    score = cosine_similarity(jd, resume)[0][0]
    return float(score)

def rank_resumes(jd_embedding, resume_embeddings, resume_names):
    scores = []
    for name, embedding in zip(resume_names, resume_embeddings):
        score = compute_similarity(jd_embedding, embedding)
        scores.append((name, round(score * 100, 1)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores