import math
import re
from collections import Counter
from typing import Dict, List, Any

# Small pure-Python TF-IDF + cosine similarity.
#
# This replaces scikit-learn here on purpose: the old code imported sklearn
# for one similarity score between two short texts, but sklearn + SciPy add
# ~190MB to the serverless function bundle — far over Vercel's 250MB limit
# for a single Python function. The maths below mirrors what the old code
# did (TfidfVectorizer, stop_words="english", ngram_range=(1, 2), smooth IDF,
# L2-normalised cosine similarity), so scores stay in the same range.

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

# Common English stop words (the same class of words sklearn's built-in
# "english" list removes — articles, pronouns, prepositions, auxiliaries).
STOP_WORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself let me more most my nor of on
once only or other ought our ours out over own same shan't she should so some
such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which
while who whom why will with you your yours yourself yourselves
""".split())


def _tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOP_WORDS]


def _ngrams(tokens: List[str]) -> List[str]:
    grams = list(tokens)
    grams.extend(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
    return grams


def _tfidf_cosine(text_a: str, text_b: str) -> float:
    """Cosine similarity of TF-IDF vectors for two documents (0.0–1.0)."""
    docs = [_ngrams(_tokens(text_a)), _ngrams(_tokens(text_b))]
    if not docs[0] or not docs[1]:
        return 0.0
    n_docs = 2
    doc_freq: Counter = Counter()
    for doc in docs:
        doc_freq.update(set(doc))
    vectors = []
    for doc in docs:
        counts = Counter(doc)
        vec = {}
        for term, count in counts.items():
            # smooth IDF, as in sklearn: ln((1 + n) / (1 + df)) + 1
            idf = math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0
            vec[term] = count * idf
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            return 0.0
        vectors.append({term: v / norm for term, v in vec.items()})
    shared = set(vectors[0]) & set(vectors[1])
    return float(sum(vectors[0][t] * vectors[1][t] for t in shared))


class JobMatcher:
    @classmethod
    def match(cls, cv_text: str, candidate_skills: List[str], target_role: str, required_role_skills: List[str], job_description: str = "") -> Dict[str, Any]:
        # Target reference text: combined role skills + optional job description
        reference_text = f"Role: {target_role}. Required Skills: {', '.join(required_role_skills)}. {job_description}"

        cv_clean = cv_text.lower()
        ref_clean = reference_text.lower()

        # TF-IDF Cosine Similarity
        try:
            sim_score = _tfidf_cosine(cv_clean, ref_clean)
            raw_match_pct = round(sim_score * 100.0, 1)
        except Exception:
            raw_match_pct = 75.0

        # Skill overlap calculation
        cand_skill_set = set([s.lower() for s in candidate_skills])
        req_skill_set = set([s.lower() for s in required_role_skills])

        matched_skills = sorted([s.title() for s in req_skill_set.intersection(cand_skill_set)])
        missing_skills = sorted([s.title() for s in req_skill_set.difference(cand_skill_set)])

        skill_overlap_ratio = len(matched_skills) / len(req_skill_set) if req_skill_set else 1.0

        # Final blended role match score (60% skill overlap + 40% TF-IDF cosine similarity)
        role_match_score = round(max(35.0, min(99.0, (skill_overlap_ratio * 60.0) + (raw_match_pct * 0.40))), 1)

        recommendations = []
        if missing_skills:
            recommendations.append(f"To raise role compatibility for {target_role}, focus on mastering {', '.join(missing_skills[:3])}.")
        if role_match_score >= 80:
            recommendations.append(f"Strong semantic alignment with {target_role} expectations.")
        else:
            recommendations.append("Incorporate role-specific terminology in work summary and project descriptions.")

        return {
            "role_match_score": role_match_score,
            "tfidf_similarity_score": raw_match_pct,
            "target_role": target_role,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "recommendations": recommendations
        }
