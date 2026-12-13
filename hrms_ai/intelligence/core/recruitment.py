"""Recruitment Intelligence: explainable candidate-to-opening matching.

score = 0.60 * required-skill coverage
      + 0.25 * TF-IDF cosine similarity (opening description vs candidate text)
      + 0.15 * experience fit
Deterministic and auditable - every score comes with matched / missing skills.
Protected attributes (name, gender, age, photo) are never used.
"""
import math
import re
from collections import Counter

STOP = set("a an the and or of to in for with on at by is are be as from this that we you our "
           "will your have has who can all any role team work experience years year".split())


def norm_skills(s):
    if not s:
        return []
    return sorted({x.strip().lower() for x in re.split(r"[,;\n|]", s) if x.strip()})


def tokens(text):
    return [t for t in re.findall(r"[a-z][a-z0-9+#.]*", (text or "").lower()) if t not in STOP and len(t) > 1]


def tfidf_cosine(doc, others):
    """Cosine between doc and each of others, IDF over the whole set."""
    docs = [tokens(doc)] + [tokens(o) for o in others]
    df = Counter(t for d in docs for t in set(d))
    N = len(docs)
    def vec(d):
        tf = Counter(d)
        return {t: (c / len(d)) * (math.log((1 + N) / (1 + df[t])) + 1) for t, c in tf.items()} if d else {}
    vs = [vec(d) for d in docs]
    q = vs[0]
    qn = math.sqrt(sum(v * v for v in q.values())) or 1
    out = []
    for v in vs[1:]:
        dot = sum(q.get(t, 0) * w for t, w in v.items())
        vn = math.sqrt(sum(w * w for w in v.values())) or 1
        out.append(dot / (qn * vn))
    return out


def experience_fit(years, min_years):
    if not min_years:
        return 1.0
    if years is None:
        return 0.5
    return max(0.0, min(1.0, years / min_years))


def rank(opening, candidates):
    """opening: {required_skills, description, min_experience}
    candidates: [{name, skills, text, experience_years}] -> ranked list."""
    req = norm_skills(opening.get("required_skills"))
    sims = tfidf_cosine(opening.get("description", "") + " " + " ".join(req),
                        [c.get("text", "") + " " + (c.get("skills") or "") for c in candidates])
    results = []
    for c, sim in zip(candidates, sims):
        have = norm_skills(c.get("skills"))
        matched = [s for s in req if s in have]
        missing = [s for s in req if s not in have]
        cov = len(matched) / len(req) if req else 0
        exp = experience_fit(c.get("experience_years"), opening.get("min_experience"))
        score = 0.60 * cov + 0.25 * sim + 0.15 * exp
        results.append({
            "name": c["name"], "score": round(100 * score, 1),
            "skill_coverage": round(cov, 3), "text_similarity": round(sim, 3),
            "experience_fit": round(exp, 3), "matched": matched, "missing": missing,
            "summary": (f"Matches {len(matched)}/{len(req)} required skills"
                        + (f" ({', '.join(matched)})" if matched else "")
                        + (f"; missing: {', '.join(missing)}" if missing else "")
                        + f". Experience fit {exp:.0%}; text similarity {sim:.2f}."),
        })
    results.sort(key=lambda r: -r["score"])
    for i, r in enumerate(results, 1):
        r["rank"] = i
    return results
