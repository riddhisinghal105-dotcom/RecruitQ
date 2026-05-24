import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def get_llm_analysis(jd_text, resume_text, candidate_name):
    prompt = f"""
You are a professional HR recruiter. Analyze how well this resume matches the job description.

JOB DESCRIPTION:
{jd_text[:2000]}

RESUME — {candidate_name}:
{resume_text[:2000]}

Respond in EXACTLY this format:
MATCH SCORE: [number from 1 to 10]

STRENGTHS:
- [strength 1]
- [strength 2]
- [strength 3]

GAPS:
- [gap 1]
- [gap 2]

SUMMARY: [One sentence recommendation]
"""
    model_names = [
        "gemini-1.0-pro",
        "gemini-pro",
        "gemini-1.5-pro",
        "gemini-1.5-flash"
    ]

    for model_name in model_names:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            return response.text
        except Exception:
            continue

    return "AI analysis unavailable — no compatible Gemini model found for your API key region."