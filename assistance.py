"""Knowledge base, urgency estimate, assistance result and contact search."""

import re, difflib, unicodedata
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import lemma, load_knowledge_files, preprocess_ml, preprocess_nn
from feature_extraction import WORD2GROUP, expand_with_synonyms
from model import predict_scores
from information_extraction import (CATEGORIES, CONTACT_TO_RULE, HAZARD_TERMS, analyze_language, load_spacy, term_regex)

CARD_ORDER = ["flood", "earthquake", "fire", "medical", "road_accident", "gas_leak", "security", "supplies", "shelter", "other"]

PRIORITY = ["fire", "gas_leak", "medical", "road_accident", "security", "earthquake", "flood", "building_damage",
            "electricity", "storm", "shelter", "supplies", "other"]

LABEL_TO_CATEGORY = {"floods": "flood", "earthquake": "earthquake", "fire": "fire", "storm": "storm",
                     "medical_help": "medical", "medical_products": "medical", "security": "security",
                     "electricity": "electricity", "buildings": "building_damage", "search_and_rescue": "other",
                     "water": "supplies", "food": "supplies", "shelter": "shelter", "refugees": "shelter"}

NEEDS = {"water": "Drinking water", "food": "Food", "shelter": "Shelter", "clothing": "Clothing",
         "medical_help": "Medical help", "medical_products": "Medicine / medical supplies",
         "search_and_rescue": "Search and rescue", "missing_people": "Missing person search",
         "money": "Financial aid", "tools": "Tools / equipment", "electricity": "Electricity",
         "refugees": "Support for displaced people"}

BASE_URGENCY = {"fire": 2, "gas_leak": 2, "medical": 2, "road_accident": 2, "security": 1, "earthquake": 2, "flood": 1,
                "storm": 1, "building_damage": 1, "electricity": 1, "supplies": 1, "shelter": 1, "other": 0}

LEVELS = ["Low", "Moderate", "High", "Critical"]
SIM_MIN, SIM_FALLBACK = 0.20, 0.30


@st.cache_resource
def load_kb():
    """Contacts + safety instructions as a separate knowledge base (never used as training data)."""
    contacts, safety = load_knowledge_files()
    kb = {"contacts_df": contacts, "contacts": {r["category"]: r for r in contacts.to_dict("records")},
          "safety": safety, "entries": {e["category"]: e for e in safety["entries"]}}
    rules = {c: list(t) for c, t in HAZARD_TERMS.items()}
    for r in kb["contacts"].values():
        if r["category"] in CONTACT_TO_RULE:
            rules[CONTACT_TO_RULE[r["category"]]] += [re.escape(k) for k in r["keywords"].split("|") if k]
    kb["rules"] = rules
    docs = {}
    for cat, meta in CATEGORIES.items():
        parts = [meta["title"]]
        for s in meta["safety"]:
            if s in kb["entries"]:
                parts += kb["entries"][s]["instructions"]
        for c in category_contact_ids(cat, kb):
            r = kb["contacts"][c]
            parts += [r["authority"], r["scope"], r["keywords"].replace("|", " ")]
        docs[cat] = preprocess_ml(" ".join(parts))
    kb["sim_cats"] = list(docs)
    kb["sim_vec"] = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(list(docs.values()))
    kb["sim_matrix"] = kb["sim_vec"].transform(list(docs.values()))
    kb["search"] = build_search_index(contacts)
    return kb


def category_contact_ids(cat, kb):
    ids = []
    for s in CATEGORIES[cat]["safety"]:
        ids += kb["entries"].get(s, {}).get("contact_categories", [])
    ids += CATEGORIES[cat]["contacts"]
    return [c for c in dict.fromkeys(ids) if c in kb["contacts"]]


def similarity_scores(ml_text, kb):
    """TF-IDF cosine similarity between the (synonym-expanded) message and each knowledge-base category."""
    expanded = expand_with_synonyms(ml_text)
    if not expanded:
        return {c: 0.0 for c in kb["sim_cats"]}, expanded
    sims = cosine_similarity(kb["sim_vec"].transform([expanded]), kb["sim_matrix"])[0]
    return dict(zip(kb["sim_cats"], sims.tolist())), expanded


def analyze_text(text, art, model_name, kb):
    """All NLP evidence for one message: preprocessing, language understanding, model scores, similarity."""
    out = analyze_language(text, kb)
    out.update({"nn": preprocess_nn(text), "ml": preprocess_ml(text), "scores": {}, "threshold": None, "model_hits": [],
                "model_error": "", "spacy_error": load_spacy()[1]})
    out["similarity"], out["expanded_query"] = similarity_scores(out["ml"], kb)
    if art and model_name:
        try:
            out["scores"], out["threshold"] = predict_scores(art, model_name, text)
            out["model_hits"] = sorted([(l, s) for l, s in out["scores"].items() if s >= out["threshold"] and l != "related"],
                                       key=lambda x: -x[1])
        except Exception as e:
            out["model_error"] = f"{model_name} could not run: {e}"
    return out


def estimate_urgency(analysis, categories):
    """Keyword and category based estimate (Low, Moderate, High, Critical)."""
    level, reasons = 0, []
    for cat in categories:
        if BASE_URGENCY.get(cat, 0) > level:
            level = BASE_URGENCY[cat]
            reasons.append(f"{CATEGORIES[cat]['title']} reported")
    if analysis:
        crit, high = analysis["urgency_terms"]["critical"], analysis["urgency_terms"]["high"]
        if crit:
            level = 3
            reasons.append("critical wording: " + ", ".join(f"'{w}'" for w in crit[:3]))
        elif high:
            level = max(level, 2)
            reasons.append("urgent wording: " + ", ".join(f"'{w}'" for w in high[:3]))
        if analysis["vulnerable"] and 1 <= level < 3:
            level += 1
            reasons.append("vulnerable person mentioned: " + ", ".join(f"'{w}'" for w in analysis["vulnerable"][:2]))
        if analysis["info_only"] and not crit and not high:
            level = min(level, 1)
            reasons = ["the message asks for information; no active emergency is described"]
    return {"level": LEVELS[level], "index": level, "reasons": reasons or ["no urgent indicators found"]}


def build_assistance(text, selected, art, model_name, kb):
    """Combine model labels, extracted information, keyword rules, TF-IDF similarity and the user's selection.
    A manual selection without text uses only the knowledge base (no model, no spaCy)."""
    text = (text or "").strip()
    evidence = {}
    def add(cat, source, detail):
        evidence.setdefault(cat, []).append((source, detail))
    if selected:
        add(selected, "user", "Selected by you")
    analysis = analyze_text(text, art, model_name, kb) if text else None
    needs, model_needs, suppressed = [], [], []
    if analysis:
        for label, score in analysis["model_hits"]:
            cat = LABEL_TO_CATEGORY.get(label)
            if NEEDS.get(label, "").lower() in analysis["not_needed"]:
                suppressed.append(f"{label.replace('_', ' ')} ({score:.0%})")     
                continue
            if cat in analysis["negated"] and cat not in analysis["rule_hits"]:
                suppressed.append(f"{label.replace('_', ' ')} ({score:.0%})")     
                continue
            if cat:
                add(cat, "model", f"{label.replace('_', ' ')} ({score:.0%})")
            if label in NEEDS:
                model_needs.append(NEEDS[label])
        for cat, hits in analysis["rule_hits"].items():
            add(cat, "rule", ", ".join(f"'{h}'" for h in hits[:3]))
        needs += [r["label"] for r in analysis["resources"]]
        if analysis["injuries"] or "medical" in analysis["rule_hits"]:
            needs.append("Medical help")
        if any(w in " ".join(analysis["rule_hits"].get("other", [])) for w in ("trapped", "stuck", "buried", "rescue")):
            needs.append("Search and rescue")
        for cat, s in analysis["similarity"].items():
            if s >= SIM_MIN and cat in evidence:
                add(cat, "similarity", f"{s:.2f}")
        if not evidence:
            top, s = max(analysis["similarity"].items(), key=lambda x: x[1])
            if s >= SIM_FALLBACK:
                add(top, "similarity", f"{s:.2f}")
    if selected and not needs:
        needs.append({"supplies": "Food and/or drinking water", "shelter": "Shelter or evacuation support",
                      "medical": "Medical help", "road_accident": "Medical help"}.get(selected, ""))
    needs = [n for n in dict.fromkeys(needs) if n]
    model_needs = [n for n in dict.fromkeys(model_needs) if n not in needs]

    ordered = sorted(evidence, key=PRIORITY.index)
    firm = [c for c in ordered if any(s != "similarity" for s, _ in evidence[c])]
    urgency = estimate_urgency(analysis, firm)
    uncertain = not ordered or not firm
    contact_ids = []
    for c in ordered:
        contact_ids += category_contact_ids(c, kb)
    if uncertain or urgency["index"] >= 2:
        contact_ids.append("general")
    contact_ids = [c for c in dict.fromkeys(contact_ids) if c in kb["contacts"]]
    instructions, seen = [], set()
    for c in ordered:
        for s in CATEGORIES[c]["safety"]:
            if s in kb["entries"] and s not in seen:
                seen.add(s)
                instructions.append((CATEGORIES[c]["title"], kb["entries"][s]))
    return {"text": text, "selected": selected, "analysis": analysis, "evidence": evidence, "categories": ordered,
            "needs": needs, "model_needs": model_needs, "suppressed": suppressed, "urgency": urgency, "uncertain": uncertain,
            "contacts": [kb["contacts"][c] for c in contact_ids], "instructions": instructions,
            "model_name": model_name if art else None}

SEARCH_STOP = {"the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "my", "me", "i", "is", "are", "was", "were", "been", "be",
               "have", "has", "had", "can", "do", "who", "what", "how", "call", "number", "phone", "hotline", "please", "need", "with"}

FIELD_WEIGHTS = {"authority": 4.0, "category": 3.0, "keywords": 3.0, "scope": 1.5}


def normalize_text(s):
    """Case-folded, accent-free, punctuation-free text with single spaces."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().casefold()
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", s).split())


def search_tokens(s):
    return [lemma(t) for t in normalize_text(s).split() if t not in SEARCH_STOP]


def build_search_index(contacts_df):
    entries = []
    for r in contacts_df.to_dict("records"):
        fields = {"authority": r["authority"], "category": r["category"].replace("_", " "),
                  "keywords": r["keywords"].replace("|", " "), "scope": r["scope"]}
        tokens = {f: set(search_tokens(v)) for f, v in fields.items()}
        entries.append({"row": r, "tokens": tokens,
                        "groups": {f: {WORD2GROUP[t] for t in ts if t in WORD2GROUP} for f, ts in tokens.items()},
                        "phrases": [normalize_text(k) for k in r["keywords"].split("|") if k] + [normalize_text(r["authority"])],
                        "doc": " ".join(" ".join(search_tokens(v)) for v in fields.values())})
    emergency_words = {lemma(w) for terms in HAZARD_TERMS.values() for t in terms for w in re.findall(r"[a-z]{4,}", t.lower())}
    vocab = set().union(*[ts for e in entries for ts in e["tokens"].values()]) | set(WORD2GROUP) | emergency_words
    vec = TfidfVectorizer(ngram_range=(1, 2)).fit([e["doc"] for e in entries])
    return {"entries": entries, "vocab": vocab, "vocab_list": sorted(vocab), "vec": vec,
            "matrix": vec.transform([e["doc"] for e in entries])}


def search_contacts(query, kb):
    """Ranked contacts for a free-text query. Returns (results, spelling corrections).
    Each result is (contact row, score, reasons). Exact hotline numbers rank first. Misspelled words are
    corrected against the emergency vocabulary; emergency types ('earthquake') map to contacts through the
    knowledge-base category mappings; TF-IDF similarity is the fallback."""
    idx, q_norm = kb["search"], normalize_text(query)
    if not q_norm:
        return [], {}
    digits = q_norm.replace(" ", "")
    if digits.isdigit():
        exact = [(e["row"], 100.0, ["exact hotline number"]) for e in idx["entries"] if e["row"]["hotline"] == digits]
        partial = [(e["row"], 50.0, ["hotline number contains " + digits]) for e in idx["entries"]
                   if len(digits) >= 2 and digits in e["row"]["hotline"] and e["row"]["hotline"] != digits]
        return exact + partial, {}
    tokens, words, corrections = [], [], {}
    for w in q_norm.split():
        if w in SEARCH_STOP:
            continue
        t = lemma(w)
        if t not in idx["vocab"] and len(t) >= 4:
            close = difflib.get_close_matches(t, idx["vocab_list"], n=1, cutoff=0.8)     
            if close:
                corrections[w] = close[0]
                t = w = close[0]
        tokens.append(t)
        words.append(w)
    fixed = " ".join(words)
    known = [t for t in tokens if t in idx["vocab"]]
    cos = cosine_similarity(idx["vec"].transform([" ".join(tokens)]), idx["matrix"])[0] if tokens else np.zeros(len(idx["entries"]))
    found = {}                                            

    def add(row, score, reasons):
        item = found.setdefault(row["hotline"], [row, 0.0, []])
        item[1] = max(item[1], score)
        item[2] += [r for r in reasons if r not in item[2]]

    for e, c in zip(idx["entries"], cos):                 
        total, reasons, matched = 0.0, [], 0
        for t in known:
            best, why = 0.0, ""
            for field, w in FIELD_WEIGHTS.items():
                if t in e["tokens"][field] and w > best:
                    best, why = w, field
                elif t in WORD2GROUP and WORD2GROUP[t] in e["groups"][field] and 0.6 * w > best:
                    best, why = 0.6 * w, f"{field} (synonym)"
            total += best
            if why:
                reasons.append(why)
                matched += 1
        score = total / len(known) if known and matched / len(known) >= 0.6 else 0.0     
        if len(tokens) > 1 and score > 0 and any(q_norm in p or (len(p.split()) > 1 and p in q_norm) for p in e["phrases"]):
            score += 2.0
            reasons.append("phrase match")
        if score >= 1.5:
            add(e["row"], score + 2 * float(c), list(dict.fromkeys(reasons)))
    for cat, terms in kb["rules"].items():                 
        if cat != "other" and any(term_regex(t).search(fixed) for t in terms):
            for i, cid in enumerate(category_contact_ids(cat, kb)):
                add(kb["contacts"][cid], 3.2 if i == 0 else 2.2, [f"emergency type: {CATEGORIES[cat]['title']}"])
    if not found:                                         
        for e, c in zip(idx["entries"], cos):
            if c >= 0.3:
                add(e["row"], float(c) * 4, ["text similarity"])
    results = [tuple(v) for v in found.values()]
    if any(r[1] >= 3 for r in results):
        results = [r for r in results if r[1] >= 2]       
    return sorted(results, key=lambda r: (-int(r[1]), int(r[0]["hotline"]))), corrections
