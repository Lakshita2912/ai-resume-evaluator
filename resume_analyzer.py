import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from docx import Document
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"  
# PART 1: Pydantic Schemas

class JobD(BaseModel):
    role: str
    required_skills: List[str]
    preferred_skills: List[str]
    minimum_experience: Optional[str] = None
    educational_requirements: List[str]
    responsibilities: List[str]


class Experience(BaseModel):
    company: Optional[str] = None
    role: Optional[str] = None
    duration: Optional[str] = None
    description: Optional[str] = None
    skills_used: List[str] = []


class Resume(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    total_experience_years: Optional[float] = None
    skills: List[str] = []
    experiences: List[Experience] = []
    projects: List[str] = []
    certifications: List[str] = []


class MatchResult(BaseModel):
    score: float
    details: Dict[str, Any]

# PART 2: File Extraction (PDF & DOCX)

def read_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def read_docx(file_path: Path) -> str:
    doc = Document(str(file_path))
    text_parts = []

    for para in doc.paragraphs:
        if para.text.strip():
            text_parts.append(para.text)

    # Extract tables as well (e.g., education tables)
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                text_parts.append(" | ".join(row_text))

    return "\n".join(text_parts)


def read_resume(file_path: Path) -> Optional[str]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(file_path)
    elif suffix == ".docx":
        return read_docx(file_path)
    return None


# PART 3: LLM Parsing & Scoring Functions


def parse_job_description(jd_text: str) -> JobD:
    job_schema = json.dumps(JobD.model_json_schema(), indent=2)

    system_prompt = f"""You are an expert HR assistant.
Analyze the job description and extract structured information.
Return ONLY valid JSON matching this schema:
{job_schema}

Rules:
- Do NOT return the schema itself.
- Do NOT include unnecessary metadata fields like properties, title, or type.
- Fill the schema with actual information extracted from the text.
- If minimum_experience is not mentioned, set it to null.
- Do NOT invent information."""

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze the following job description:\n\n{jd_text}"},
        ],
    )

    job_data = json.loads(response.choices[0].message.content)
    return JobD(**job_data)


def parse_resume(resume_text: str) -> Resume:
    resume_schema = json.dumps(Resume.model_json_schema(), indent=2)

    system_prompt = f"""You are an expert resume parser.
Extract structured candidate information from the resume text.
Different resumes use different headings (e.g., Experience, Work History, Employment, Internships). Map all relevant work/internship entries to experiences, and collect skills mentioned anywhere in the resume.

Return ONLY valid JSON matching this schema:
{resume_schema}

Rules:
- Do NOT return the schema itself.
- Do NOT invent information.
- If a list field has no information, return an empty list [].
- If a scalar field is missing, return null."""

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Parse the following resume:\n\n{resume_text}"},
        ],
    )

    resume_data = json.loads(response.choices[0].message.content)
    return Resume(**resume_data)


def final_score(job: JobD, parsed_resume: Resume) -> MatchResult:
    match_schema = json.dumps(MatchResult.model_json_schema(), indent=2)

    prompt = f"""You are an HR recruiter. Compare the candidate's resume against the job description and score the fit from 0 to 100.

Job Description:
{job.model_dump_json(indent=2)}

Candidate Resume:
{parsed_resume.model_dump_json(indent=2)}

Return ONLY valid JSON matching this schema:
{match_schema}

Inside the "details" object, include:
- candidate_name (string)
- matching_skills (list of strings)
- missing_skills (list of strings)
- experience_requirement_met (boolean or string)
- final_verdict (short 1-2 sentence explanation of the score)"""

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )

    result_data = json.loads(response.choices[0].message.content)
    return MatchResult(**result_data)


# PART 4: Main Pipeline


def main():
    # Paste any real Job Description here
    job_description_text = """
    Software Development Engineer I (SDE-1)
    Basic Qualifications:
    - Bachelor's degree in Computer Science, Engineering, or equivalent.
    - Proficiency in at least one modern programming language such as C++, Java, or Python.
    - Strong foundation in Data Structures, Algorithms, and OOP.
    Preferred Qualifications:
    - Experience with Cloud platforms (AWS/GCP), Docker, Kubernetes, or CI/CD.
    - Familiarity with SQL/NoSQL databases and Git.
    Responsibilities:
    - Design, develop, test, and deploy scalable backend services.
    """

    print("Parsing Job Description...")
    job = parse_job_description(job_description_text)
    print(f"Role detected: {job.role}\n")

    resumes_folder = Path("resumes")
    if not resumes_folder.exists():
        print("Create a 'resumes/' folder and add .pdf or .docx files first.")
        return

    all_results = []

    for file_path in resumes_folder.iterdir():
        if file_path.suffix.lower() not in {".pdf", ".docx"}:
            continue

        print(f"Processing: {file_path.name}")
        resume_text = read_resume(file_path)
        if not resume_text:
            continue

        parsed_resume = parse_resume(resume_text)
        time.sleep(5)  # Rate-limit buffer between LLM calls

        result = final_score(job, parsed_resume)
        time.sleep(5)  # Rate-limit buffer before next resume

        print(f" -> Score: {result.score}%\n")
        all_results.append({
            "name": parsed_resume.name or file_path.stem,
            "file": file_path.name,
            "score": result.score,
            "details": result.details,
        })

    if not all_results:
        print("No valid resumes found in 'resumes/'.")
        return

    all_results.sort(key=lambda x: x["score"], reverse=True)

    print("=" * 40)
    print("TOP 2 CANDIDATES")
    print("=" * 40)
    for candidate in all_results[:2]:
        print(f"{candidate['name']} ({candidate['score']}%)")
        print(f"Verdict: {candidate['details'].get('final_verdict')}\n")

    print("=" * 40)
    print("BOTTOM 2 CANDIDATES")
    print("=" * 40)
    for candidate in all_results[-2:]:
        print(f"{candidate['name']} ({candidate['score']}%)")
        print(f"Verdict: {candidate['details'].get('final_verdict')}\n")


if __name__ == "__main__":
    main()
