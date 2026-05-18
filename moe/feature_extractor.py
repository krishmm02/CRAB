"""
feature_extractor.py
--------------------
Extracts interpretable, LLM-free features from a CRAB pairwise sample.
All features are computable BEFORE calling any model — this is what the
router uses to decide which expert LLM to query.

Feature groups:
  1. Article overlap      — signals C/D boundary (same article coverage?)
  2. Event concreteness   — signals A/B boundary (abstract vs concrete cause?)
  3. Cross-mention        — does article_b talk about event_a's subject?
  4. Causal language      — explicit causal markers in the articles
  5. Named entity proxy   — shared actors/orgs between events and articles
  6. Topic                — topic_id (genre signal)
  7. Structural           — lengths, ratios
"""

import re
import math
from collections import Counter


# ── Vocabulary lists ──────────────────────────────────────────────────────────

ABSTRACT_MARKERS = {
    "sentiment", "trend", "movement", "shift", "wave", "rise", "decline",
    "pressure", "crisis", "tensions", "concerns", "mood", "atmosphere",
    "attitude", "perception", "climate", "spirit", "discontent", "frustration",
    "dissatisfaction", "opposition", "support", "popularity", "confidence",
    "uncertainty", "instability", "unrest", "backlash", "momentum",
    "narrative", "rhetoric", "polarization", "grievances", "erosion",
    "deterioration", "collapse", "surge", "tide", "force", "push",
    "demand", "calls", "protest", "anger", "distrust",
}

CONCRETE_MARKERS = {
    "filed", "appointed", "announced", "launched", "signed", "killed",
    "arrested", "elected", "defeated", "won", "lost", "resigned", "fired",
    "passed", "voted", "approved", "rejected", "dismissed", "ruled",
    "acquired", "merged", "purchased", "sold", "released", "published",
    "indicted", "charged", "sentenced", "ordered", "banned", "suspended",
    "deployed", "struck", "bombed", "invaded", "withdrew", "negotiated",
    "agreed", "confirmed", "denied", "testified", "convicted", "acquitted",
}

CAUSAL_MARKERS = [
    r"\bcaused\b", r"\bled to\b", r"\bresulted in\b", r"\bbecause\b",
    r"\bdue to\b", r"\btriggered\b", r"\bprompted\b", r"\bforced\b",
    r"\benabled\b", r"\bcontributed to\b", r"\bresponsible for\b",
    r"\bdrove\b", r"\bspurred\b", r"\bfueled\b", r"\bprecipitated\b",
    r"\bin response to\b", r"\bfollowing\b", r"\bas a result\b",
    r"\bconsequently\b", r"\btherefore\b", r"\bthus\b",
]

PERSON_PATTERN  = re.compile(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b')   # "John Smith"
ORG_PATTERN     = re.compile(r'\b[A-Z]{2,}\b')                   # "FBI", "UBS", "NATO"
DATE_PATTERN    = re.compile(r'\b(19|20)\d{2}\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}\b', re.I)
NUMBER_PATTERN  = re.compile(r'\b\d+\.?\d*\s?(%|billion|million|thousand|percent)\b', re.I)


# ── Low-level text utilities ──────────────────────────────────────────────────

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def word_set(text: str) -> set[str]:
    stopwords = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "as", "is", "was", "are",
        "were", "be", "been", "has", "have", "had", "that", "this",
        "it", "its", "he", "she", "they", "we", "who", "which", "not",
        "after", "before", "while", "also", "than", "more", "into", "over",
    }
    return set(tokenize(text)) - stopwords


def jaccard(s1: set, s2: set) -> float:
    if not s1 and not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def tfidf_cosine(text_a: str, text_b: str) -> float:
    """Lightweight TF-IDF cosine similarity without sklearn dependency."""
    def tfidf_vec(text, all_docs):
        tokens = tokenize(text)
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        vec = {}
        for term, count in tf.items():
            df = sum(1 for d in all_docs if term in tokenize(d))
            idf = math.log((len(all_docs) + 1) / (df + 1)) + 1
            vec[term] = (count / total) * idf
        return vec

    docs = [text_a, text_b]
    va = tfidf_vec(text_a, docs)
    vb = tfidf_vec(text_b, docs)
    vocab = set(va) | set(vb)
    dot = sum(va.get(t, 0) * vb.get(t, 0) for t in vocab)
    norm_a = math.sqrt(sum(v ** 2 for v in va.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in vb.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def causal_score(text: str) -> float:
    """Fraction of causal marker hits relative to sentence count."""
    sentences = [s for s in re.split(r'[.!?]', text) if s.strip()]
    if not sentences:
        return 0.0
    hits = sum(
        1 for s in sentences
        if any(re.search(pat, s, re.I) for pat in CAUSAL_MARKERS)
    )
    return hits / len(sentences)


def abstract_score(text: str) -> float:
    """Count of abstract marker words / total word count."""
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    hits = sum(1 for t in tokens if t in ABSTRACT_MARKERS)
    return hits / len(tokens)


def concrete_score(text: str) -> float:
    """Count of concrete marker words / total word count."""
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    hits = sum(1 for t in tokens if t in CONCRETE_MARKERS)
    return hits / len(tokens)


def extract_entities(text: str) -> set[str]:
    """Proxy NER: person names + uppercase acronyms."""
    persons = set(PERSON_PATTERN.findall(text))
    orgs    = set(ORG_PATTERN.findall(text))
    return persons | orgs


def cross_mention_score(event_tokens: set, article_text: str) -> float:
    """How much of the event's keywords appear in the OTHER article?"""
    if not event_tokens:
        return 0.0
    art_words = word_set(article_text)
    return len(event_tokens & art_words) / len(event_tokens)


# ── Main feature extractor ────────────────────────────────────────────────────

FEATURE_NAMES = [
    # Article overlap (C/D signal)
    "art_jaccard",          # word-level Jaccard between articles
    "art_tfidf_sim",        # TF-IDF cosine sim between articles
    "art_len_ratio",        # len(art_a) / len(art_b)  (imbalanced coverage)
    "art_a_len_log",        # log(word count of article_a)
    "art_b_len_log",        # log(word count of article_b)

    # Event concreteness (A/B signal) — vocabulary-based
    "event_a_abstract",     # abstract marker density in event_a
    "event_a_concrete",     # concrete marker density in event_a
    "event_b_abstract",     # abstract marker density in event_b
    "event_b_concrete",     # concrete marker density in event_b
    "event_a_len",          # word count of event_a
    "event_b_len",          # word count of event_b
    "event_overlap",        # Jaccard between event_a & event_b word sets

    # Event structural cues
    "event_a_has_person",   # 1 if event_a contains a person name pattern
    "event_a_has_org",      # 1 if event_a contains an org acronym
    "event_a_has_date",     # 1 if event_a contains a year/date
    "event_a_has_number",   # 1 if event_a contains a quantified figure
    "event_b_has_person",
    "event_b_has_org",
    "event_b_has_date",

    # Cross-mention (causal proximity signal)
    "event_a_in_art_b",     # keywords of event_a found in article_b?
    "event_b_in_art_a",     # keywords of event_b found in article_a?
    "entity_cross_overlap", # entity overlap: art_a entities in art_b

    # Causal language density
    "causal_score_a",       # causal marker density in article_a
    "causal_score_b",       # causal marker density in article_b
    "causal_score_events",  # causal markers in concatenated events

    # Entity-based concreteness (A/B signal — more robust than vocab markers)
    # Abstract events have FEW named entities (sentiment, trend, movement...)
    # Concrete events have MANY named entities (John Smith filed, UBS acquired...)
    "event_a_entity_density",   # entity count / event_a word count
    "event_b_entity_density",   # entity count / event_b word count
    "event_a_entity_count",     # raw entity count in event_a
    "event_b_entity_count",     # raw entity count in event_b
    "art_a_entity_density",     # entity density in article_a
    "entity_a_b_ratio",         # event_a_entities / event_b_entities (directional signal)

    # Topic (genre signal)
    "topic_id",             # raw topic integer — tree models handle this natively
]


def extract_features(sample: dict) -> dict:
    """
    Extract all features from a raw CRAB sample dict.
    Keys expected: article_a, article_b, event_a, event_b, topic_id
    Returns an ordered dict mapping feature_name → float value.
    """
    art_a  = sample.get("article_a", "")
    art_b  = sample.get("article_b", "")
    ev_a   = sample.get("event_a", "")
    ev_b   = sample.get("event_b", "")
    topic  = sample.get("topic_id", 0)

    ws_art_a = word_set(art_a)
    ws_art_b = word_set(art_b)
    ws_ev_a  = word_set(ev_a)
    ws_ev_b  = word_set(ev_b)

    art_a_words = max(len(tokenize(art_a)), 1)
    art_b_words = max(len(tokenize(art_b)), 1)

    ent_a = extract_entities(art_a)
    ent_b = extract_entities(art_b)
    ent_ev_a = extract_entities(ev_a)
    ent_ev_b = extract_entities(ev_b)

    # Entity cross overlap (articles)
    ent_union = ent_a | ent_b
    ent_inter = ent_a & ent_b
    entity_cross = len(ent_inter) / max(len(ent_union), 1)

    feats = {
        # Article overlap
        "art_jaccard":          jaccard(ws_art_a, ws_art_b),
        "art_tfidf_sim":        tfidf_cosine(art_a, art_b),
        "art_len_ratio":        min(art_a_words / art_b_words, 5.0),  # cap at 5
        "art_a_len_log":        math.log(art_a_words + 1),
        "art_b_len_log":        math.log(art_b_words + 1),

        # Event concreteness
        "event_a_abstract":     abstract_score(ev_a),
        "event_a_concrete":     concrete_score(ev_a),
        "event_b_abstract":     abstract_score(ev_b),
        "event_b_concrete":     concrete_score(ev_b),
        "event_a_len":          len(tokenize(ev_a)),
        "event_b_len":          len(tokenize(ev_b)),
        "event_overlap":        jaccard(ws_ev_a, ws_ev_b),

        # Event structural cues
        "event_a_has_person":   float(bool(PERSON_PATTERN.search(ev_a))),
        "event_a_has_org":      float(bool(ORG_PATTERN.search(ev_a))),
        "event_a_has_date":     float(bool(DATE_PATTERN.search(ev_a))),
        "event_a_has_number":   float(bool(NUMBER_PATTERN.search(ev_a))),
        "event_b_has_person":   float(bool(PERSON_PATTERN.search(ev_b))),
        "event_b_has_org":      float(bool(ORG_PATTERN.search(ev_b))),
        "event_b_has_date":     float(bool(DATE_PATTERN.search(ev_b))),

        # Cross-mention
        "event_a_in_art_b":     cross_mention_score(ws_ev_a, art_b),
        "event_b_in_art_a":     cross_mention_score(ws_ev_b, art_a),
        "entity_cross_overlap": entity_cross,

        # Causal language
        "causal_score_a":       causal_score(art_a),
        "causal_score_b":       causal_score(art_b),
        "causal_score_events":  causal_score(ev_a + " " + ev_b),

        # Entity-based concreteness
        "event_a_entity_density": len(ent_ev_a) / max(len(tokenize(ev_a)), 1),
        "event_b_entity_density": len(ent_ev_b) / max(len(tokenize(ev_b)), 1),
        "event_a_entity_count":   float(len(ent_ev_a)),
        "event_b_entity_count":   float(len(ent_ev_b)),
        "art_a_entity_density":   len(ent_a) / max(art_a_words, 1) * 100,
        "entity_a_b_ratio":       len(ent_ev_a) / max(len(ent_ev_b), 1),

        # Topic
        "topic_id":             float(topic),
    }

    assert list(feats.keys()) == FEATURE_NAMES, "Feature name mismatch!"
    return feats


def features_to_vector(feats: dict) -> list[float]:
    return [feats[name] for name in FEATURE_NAMES]


# ── CLI: inspect features on one sample ──────────────────────────────────────
if __name__ == "__main__":
    import json, sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/test_sets/stratified_60_test.jsonl"
    n    = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    with open(path) as f:
        samples = [json.loads(l) for l in f if l.strip()][:n]

    for i, s in enumerate(samples):
        print(f"\n{'='*60}")
        print(f"Sample {i+1}  |  topic={s['topic_id']}  gold={s['class']}  score={s['score']}")
        print(f"Event A: {s['event_a']}")
        print(f"Event B: {s['event_b']}")
        feats = extract_features(s)
        print("\nFeatures:")
        for name, val in feats.items():
            print(f"  {name:<30} {val:.4f}")
