"""Rule-based language understanding: NER, negation, intents, resources, people and highlighting."""

import re, html
from functools import lru_cache
import streamlit as st

SPACY_HELP = "pip install spacy   then   python -m spacy download en_core_web_sm"

PLACES = ["Cairo", "Giza", "Alexandria", "Port Said", "Port Fouad", "Suez", "Ismailia", "Luxor", "Aswan", "Mansoura",
          "Tanta", "Zagazig", "Damietta", "Assiut", "Sohag", "Minya", "Fayoum", "Beni Suef", "Hurghada", "Sharm El Sheikh",
          "Sinai", "Marsa Matruh", "Kafr El Sheikh", "Qena", "Damanhur", "Banha", "Nasr City", "Maadi", "Heliopolis",
          "Zamalek", "Dokki", "Shubra", "New Cairo", "6th of October", "Tahrir Square", "Nile"]

ENTITY_GROUPS = {"GPE": "Location", "LOC": "Location", "FAC": "Location", "PERSON": "Person", "ORG": "Organization",
                 "DATE": "Date / time", "TIME": "Date / time", "CARDINAL": "Quantity", "QUANTITY": "Quantity"}


@st.cache_resource
def load_spacy():
    """Returns (spaCy objects or None, error message). The app keeps working without spaCy (no NER)."""
    try:
        import spacy
        from spacy.matcher import PhraseMatcher
        nlp = spacy.load("en_core_web_sm")
    except Exception as e:
        return None, f"spaCy model not available ({type(e).__name__}). Install with:  {SPACY_HELP}"
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("PLACE", [nlp.make_doc(p) for p in PLACES])
    return {"nlp": nlp, "places": matcher}, ""


def run_ner(text):
    """Named entities as (start, end, group, text, spaCy label). Gazetteer matches catch lowercase place names."""
    sp, _ = load_spacy()
    if not sp:
        return []
    doc = sp["nlp"](text)
    found = [(e.start_char, e.end_char, ENTITY_GROUPS[e.label_], e.text, e.label_) for e in doc.ents if e.label_ in ENTITY_GROUPS]
    for _, s, e in sp["places"](doc):
        span = doc[s:e]
        if not any(span.start_char < f[1] and f[0] < span.end_char for f in found):
            found.append((span.start_char, span.end_char, "Location", span.text, "PLACE"))
    return sorted(found)

NEG_RE = re.compile(r"\b(?:no|not|never|without|nobody|nothing|none|nor|neither|cannot|"
                    r"(?:do|does|did|is|are|was|were|have|has|had|wo|ca|could|would|should)n['’]?t)\b", re.I)

CLAUSE_SPLIT = re.compile(r"(?<!\d)[.,](?!\d)|[!?;:\n]+|\b(?:but|however|although|though|yet|except|whereas|while)\b", re.I)

NEED_RE = re.compile(r"\b(?:need|needs|needed|needing|lack|lacking|lacks|shortage|short of|out of|(?:run|ran|running) out|"
                     r"require[sd]?|looking for|want|send|bring|please|urgent(?:ly)?|asking for|request|give us|provide|"
                     r"cannot find|can['’]?t find|unable to (?:get|find))\b", re.I)

NOT_NEEDED_RE = re.compile(r"\b(?:no ?one|nobody|none|(?:do|does|did)(?: not|n['’]?t)|not)\s+(?:\w+\s+){0,2}?(?:need|needs|want|require)s?\b", re.I)


def clause_spans(text):
    """Split a message into clauses at punctuation and at words like 'but', so negation stays inside its clause."""
    spans, pos = [], 0
    for m in CLAUSE_SPLIT.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()] or [(0, len(text))]


def clause_of(clauses, position):
    return next(((s, e) for s, e in clauses if s <= position <= e), clauses[-1])


@lru_cache(maxsize=None)
def term_regex(term):
    return re.compile(r"\b(?:%s)(?:s|es|ed|ing|d)?\b" % term, re.I)


def negated_before(text, clauses, start):
    """True if a negation word occurs in the same clause within the four words before `start`."""
    cs, _ = clause_of(clauses, start)
    return bool(NEG_RE.search(" ".join(text[cs:start].split()[-4:])))


def find_terms(text, terms, clauses):
    """All matches of the terms with offsets and a negation flag."""
    hits = []
    for term in terms:
        for m in term_regex(term).finditer(text):
            hits.append({"text": m.group(0), "start": m.start(), "end": m.end(), "negated": negated_before(text, clauses, m.start())})
    return hits


def uniq(items):
    return list(dict.fromkeys(i.lower().strip() for i in items))

INJURY_TERMS = ["injured", "injury", "injuries", "wounded", "hurt", "bleeding", "bleed", "unconscious", "fainted", "heart attack",
                "fracture", "broken (?:bone|leg|arm|rib|ribs|wrist|ankle)", "(?:difficulty|trouble) breathing", "breathing difficulty",
                "(?:is not|isn['’]?t|not|stopped) breathing", "(?:can ?not|can['’]?t|unable to) breathe", "chest pain",
                "seizure", "allergic reaction", "poisoning", "burns?", "severe pain"]

CONDITION_TERMS = ["pregnan\\w*", "diabet\\w*", "asthma\\w*", "epilep\\w*", "heart (?:disease|problems?|condition)", "fever",
                   "dehydrat\\w*", "disabled", "wheelchair", "bedridden", "chronic (?:illness|disease)", "blood pressure"]

HAZARD_TERMS = {
    "flood": ["flood", "flash flood", "submerged", "inundat\\w*", "water (?:is )?(?:rising|entered|inside|everywhere)", "rising water"],
    "earthquake": ["earthquake", "quake", "tremor", "aftershock", "(?:ground|building) (?:is )?shaking"],
    "fire": ["fire", "flame", "smoke", "burning", "blaze", "caught fire", "on fire"],
    "storm": ["storm", "hurricane", "cyclone", "tornado", "lightning", "thunder", "strong winds?", "heavy rain"],
    "medical": INJURY_TERMS + ["medical (?:help|emergency|assistance|aid)", "ambulance", "doctor", "paramedic"],
    "road_accident": ["road accident", "traffic accident", "car accident", "vehicle accident", "car crash", "crash", "collision",
                      "hit by a car", "run over", "overturned"],
    "gas_leak": ["gas leak", "leaking gas", "gas (?:is )?leaking", "smell(?:s)? (?:of )?gas", "gas smell", "gas odou?r", "gas cylinder",
                 "gas explosion"],
    "security": ["theft", "stole", "stolen", "steal", "robbery", "robbed", "robber", "burglar", "burglary", "thief", "thieves", "mugged",
                 "mugging", "snatched", "pickpocket", "broke into", "break in", "assault", "attacked", "intruder", "looting",
                 "kidnap", "weapon", "gun", "harass", "threaten", "following me"],
    "electricity": ["power line", "fallen wire", "electric shock", "electrocut\\w*", "short circuit", "sparks", "live wire"],
    "building_damage": ["(?:house|home|building|wall|roof|apartment|flat)s? (?:was |were |is |are |got |has been |have been )?"
                        "(?:badly |severely |partly |heavily )?(?:damaged|destroyed|collapsed|cracked)",
                        "collapsed (?:building|house|wall|roof)", "building collapse", "unsafe building", "cracks in", "structural damage"],
    "other": ["trapped", "stuck", "rescue", "missing person", "buried", "emergency", "disaster"],
}

CONTACT_TO_RULE = {"security": "security", "medical": "medical", "fire": "fire", "gas_leak": "gas_leak",
                   "electricity": "electricity", "traffic": "road_accident"}

RESOURCES = {
    "Drinking water": ("supplies", ["drinking water", "clean water", "safe water", "bottled water", "(?<!flood )(?<!rain )(?<!sea )(?<!storm )water"],
                       ["thirst\\w*", "dehydrat\\w*", "water shortage"]),
    "Food": ("supplies", ["food", "meals?", "bread", "groceries", "rations?"], ["hungry", "hunger", "starv\\w*", "food shortage"]),
    "Medicine / medical supplies": ("medical", ["medicine", "medication", "insulin", "bandages?", "first aid", "oxygen", "medical supplies"], []),
    "Shelter": ("shelter", ["shelter", "tents?", "place to stay", "somewhere to (?:stay|sleep)", "roof over"],
                ["homeless", "displaced", "lost (?:our|my) (?:home|house)", "nowhere to (?:stay|go|sleep)", "evacuat\\w*"]),
    "Transport": ("shelter", ["transport(?:ation)?", "boat", "ride", "bus"], []),
    "Electricity": ("electricity", ["electricity", "electric power", "power"], ["power outage", "power cut", "blackout"]),
    "Clothing": ("supplies", ["blankets?", "clothes", "clothing", "warm clothes"], []),
    "Fuel": ("supplies", ["fuel", "petrol", "diesel", "gasoline"], []),
    "Baby supplies": ("supplies", ["baby formula", "baby milk", "diapers", "nappies"], []),
}

REQUESTS = {
    "Ambulance": ["ambulance", "paramedics?"], "Police": ["police", "cops?", "security forces"],
    "Fire brigade": ["fire (?:truck|brigade|department|engine|service)", "firefighters?", "firemen"],
    "Rescue team": ["rescue (?:team|workers|services?)", "search and rescue", "rescuers?", "civil defen[cs]e"],
    "Doctor / medical team": ["doctors?", "nurses?", "medics?", "medical (?:team|help|assistance|aid)"],
    "Evacuation": ["evacuat\\w*", "get us out", "take us out"],
}

REQUEST_CUE = re.compile(r"\b(?:need|needs|send|call|calling|bring|require|want|please|help|urgent|come|get|contact|reach|dispatch|asap)\b", re.I)
GENERAL_HELP = re.compile(r"\b(?:help (?:me|us)|please help|need (?:urgent |immediate )?help|save (?:me|us)|send (?:someone|help)|sos)\b", re.I)
NUM_WORDS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|hundred"

PEOPLE_NOUNS = ["mother", "mom", "mum", "mama", "father", "dad", "papa", "brother", "sister", "son", "daughter", "wife", "husband",
                "grandmother", "grandfather", "grandma", "grandpa", "grandparent", "parent", "child", "children", "kid", "baby",
                "babies", "infant", "toddler", "family", "families", "neighbor", "neighbour", "friend", "colleague", "people",
                "person", "man", "men", "woman", "women", "boy", "girl", "elderly", "student", "worker", "passenger", "driver",
                "patient", "someone", "somebody", "everyone", "resident", "villager", "tourist", "teacher"]

_PN = "|".join(sorted(PEOPLE_NOUNS, key=len, reverse=True))
PEOPLE_RE = re.compile(rf"\b(?:(?:my|our|his|her|their|your)\s+)?(?:(?:elderly|old|sick|injured|pregnant|disabled|young|little)\s+)?(?:{_PN})(?:s|es)?\b", re.I)
COUNT_RE = re.compile(rf"\b(?:\d+|{NUM_WORDS})\s+(?:more\s+|injured\s+|elderly\s+|young\s+|small\s+)?(?:{_PN})(?:s|es)?\b", re.I)

GROUP_COUNT_RE = re.compile(rf"\b(?:family|group|party) of\s+(?:\d+|{NUM_WORDS})\b|\b(?:we are|there are|we're)\s+(?:\d+|{NUM_WORDS})\b"
                            r"(?!\s*(?:days?|hours?|minutes?|years?|km|floors?))", re.I)

VULNERABLE_RE = re.compile(r"\b(?:child|children|kid|baby|babies|infant|toddler|elderly|pregnant|disabled|grandmother|grandfather|grandma|grandpa)", re.I)

CRITICAL_TERMS = ["trapped", "buried", "stuck under", "(?:is not|isn['’]?t|not|stopped) breathing", "(?:can ?not|can['’]?t|unable to) breathe",
                  "unconscious", "unresponsive", "heavy bleeding", "bleeding (?:heavily|badly|a lot)", "severe bleeding", "drowning",
                  "heart attack", "dying", "explosion", "on fire", "caught fire", "life[- ]threatening", "collapsed (?:building|house)",
                  "building collapsed"]

HIGH_TERMS = ["injured", "injury", "injuries", "wounded", "bleeding", "attacked", "armed", "urgent", "immediately", "right now", "asap",
              "fracture", "broken (?:bone|leg|arm|rib)", "electric shock", "sparks", "fallen (?:power )?(?:line|wire)s?", "assault", "kidnap",
              "weapon", "gun", "threaten", "following me"]

INTENT_PATTERNS = {
    "Requesting immediate assistance": [r"\bhelp (?:me|us)\b", r"\bplease help\b", r"\bneed (?:urgent |immediate )?help\b", r"\burgent(?:ly)?\b",
                                        r"\bimmediately\b", r"\bright now\b", r"\basap\b", r"\bsave (?:me|us)\b", r"\bsend (?:someone|help|an? ambulance|the police)\b",
                                        r"\bsos\b", r"\bcome (?:quickly|fast)\b", r"\bplease (?:come|send)\b"],
    "Requesting medical help": [r"\b(?:need|send|call|get|want)\b.{0,25}\b(?:doctor|ambulance|paramedic|nurse|medic)", r"\bmedical (?:help|assistance|attention)\b"],
    "Searching for contact information": [r"\bphone number\b", r"\bhotline\b", r"\bwho (?:should|can|do) (?:i|we) (?:call|contact)\b",
                                          r"\bhow (?:can|do|should) (?:i|we) (?:contact|reach|call)\b", r"\bcontact (?:info|information|details)\b",
                                          r"\bwhich number\b", r"\bemergency number\b", r"\bnumber (?:for|of|to call)\b"],
    "Asking for safety instructions": [r"\bwhat (?:should|do|can) (?:i|we) do\b", r"\bwhat to do\b", r"\bsafety (?:tips|instructions|advice|measures)\b",
                                       r"\bis it safe\b", r"\bprecautions?\b", r"\bhow to (?:stay safe|protect|survive|prepare|react)\b", r"\badvice\b",
                                       r"\binstructions?\b", r"\bhow (?:do|can|should) (?:i|we) (?:stay|keep|protect|stop|handle)\b"],
}

CONDITIONAL_RE = re.compile(r"\b(?:what if|if (?:there|a|an|the|i|we)|in case of|in case|when there is|should .{0,25} happen)\b", re.I)


def find_people(text):
    """Affected people ('my mother', '3 children') and explicit counts. Only what is written in the message."""
    counts = [m for m in COUNT_RE.finditer(text)] + [m for m in GROUP_COUNT_RE.finditer(text)]
    people = [m for m in PEOPLE_RE.finditer(text) if not any(c.start() <= m.start() and m.end() <= c.end() for c in counts)]
    spans = [(m.start(), m.end(), "people", "affected person") for m in people + counts]
    names = uniq([m.group(0) for m in people])
    count_texts = uniq([m.group(0) for m in counts])
    vulnerable = [n for n in names + count_texts if VULNERABLE_RE.search(n)]
    return names, count_texts, vulnerable, spans


def find_resources(text, clauses):
    """Required resources. 'no drinking water' = missing resource (a need); 'we have water' is not a need."""
    out, skipped = [], []
    for label, (cat, terms, implied) in RESOURCES.items():
        for term in implied:
            for m in term_regex(term).finditer(text):
                out.append({"label": label, "category": cat, "text": m.group(0), "start": m.start(), "end": m.end(), "how": "implied"})
        for term in terms:
            for m in term_regex(term).finditer(text):
                cs, ce = clause_of(clauses, m.start())
                if NOT_NEEDED_RE.search(text[cs:m.start()]):          
                    skipped.append({"label": label, "text": m.group(0), "start": m.start(), "end": m.end()})
                    continue
                if negated_before(text, clauses, m.start()):
                    how = "missing"
                elif NEED_RE.search(text[cs:ce]):
                    how = "requested"
                else:
                    continue
                out.append({"label": label, "category": cat, "text": m.group(0), "start": m.start(), "end": m.end(), "how": how})
    return out, skipped


def find_requests(text, clauses):
    labels, spans = [], []
    for label, terms in REQUESTS.items():
        for h in find_terms(text, terms, clauses):
            cs, ce = clause_of(clauses, h["start"])
            if not h["negated"] and REQUEST_CUE.search(text[cs:ce]):
                labels.append(label)
                spans.append((h["start"], h["end"], "request", label))
    for m in GENERAL_HELP.finditer(text):
        labels.append("General help")
        spans.append((m.start(), m.end(), "request", "General help"))
    return list(dict.fromkeys(labels)), spans


def extract_locations(text, ents):
    """Locations from NER / gazetteer, plus capitalised names after 'in / at / near' as a fallback."""
    places = [e for e in ents if e[2] == "Location"]
    for m in re.finditer(r"\b(?:in|at|near|from|around|outside)\s+(?:the\s+)?([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){0,2})", text):
        if not any(p[0] < m.end(1) and m.start(1) < p[1] for p in places):
            places.append((m.start(1), m.end(1), "Location", m.group(1), "PATTERN"))
    return sorted(places)


def detect_intents(text, rule_hits, resources, injuries, requests):
    """Rule-based intent detection; a message can have several intents."""
    found = {}
    for intent, patterns in INTENT_PATTERNS.items():
        for p in patterns:
            m = re.search(p, text, re.I)
            if m:
                found[intent] = m.group(0)
                break
    if requests and "Requesting immediate assistance" not in found and any(r for r in requests if r != "General help"):
        found["Requesting immediate assistance"] = ", ".join(requests)
    if injuries and "Requesting medical help" not in found and ("Ambulance" in requests or "Doctor / medical team" in requests):
        found["Requesting medical help"] = ", ".join(requests)
    if resources:
        found["Requesting essential resources"] = ", ".join(uniq(r["label"] for r in resources))
    hazards = [c for c in rule_hits if c in HAZARD_TERMS and c != "other"]
    info_only = bool(CONDITIONAL_RE.search(text)) and (found.keys() & {"Searching for contact information", "Asking for safety instructions"})
    if (hazards or injuries) and not info_only:
        found["Reporting an emergency"] = next(iter([h for c in hazards for h in rule_hits[c]] + injuries), "emergency described")
    order = ["Reporting an emergency", "Requesting immediate assistance", "Requesting medical help", "Requesting essential resources",
             "Searching for contact information", "Asking for safety instructions"]
    return {k: found[k] for k in order if k in found}, bool(info_only)


def merge_spans(spans):
    """Drop overlapping highlight spans (earlier / longer span wins)."""
    kept, last = [], -1
    for s in sorted(spans, key=lambda x: (x[0], -(x[1] - x[0]))):
        if s[0] >= last:
            kept.append(s)
            last = s[1]
    return kept

CATEGORIES = {
    "flood": {"title": "Floods", "icon": "🌊", "desc": "Rising water, flooded homes or roads", "safety": ["flood"], "contacts": []},
    "earthquake": {"title": "Earthquakes", "icon": "🏚️", "desc": "Shaking, aftershocks, damaged structures", "safety": ["earthquake"], "contacts": []},
    "fire": {"title": "Fires", "icon": "🔥", "desc": "Fire, flames or heavy smoke", "safety": ["fire"], "contacts": []},
    "medical": {"title": "Medical Emergencies", "icon": "🩺", "desc": "Injury, illness, someone needs a doctor", "safety": ["medical"], "contacts": []},
    "road_accident": {"title": "Road Accidents", "icon": "🚗", "desc": "Car crash, collision, injured on the road", "safety": ["medical"], "contacts": ["traffic", "medical"]},
    "gas_leak": {"title": "Gas Leaks", "icon": "💨", "desc": "Smell of gas or a suspected leak", "safety": ["gas_leak"], "contacts": []},
    "security": {"title": "Theft & Security", "icon": "🚨", "desc": "Theft, robbery, assault or intruders", "safety": ["security"], "contacts": []},
    "supplies": {"title": "Food & Water Shortage", "icon": "💧", "desc": "No drinking water or food", "safety": [], "contacts": ["general", "water_utility"]},
    "shelter": {"title": "Shelter & Evacuation", "icon": "🏠", "desc": "Homeless, displaced or need to evacuate", "safety": ["building_damage"], "contacts": ["general"]},
    "other": {"title": "Other Emergencies", "icon": "❗", "desc": "Anything else that needs urgent help", "safety": [], "contacts": ["general"]},
    "storm": {"title": "Storms", "icon": "⛈️", "desc": "", "safety": ["storm"], "contacts": []},
    "electricity": {"title": "Electricity", "icon": "⚡", "desc": "", "safety": ["electricity"], "contacts": []},
    "building_damage": {"title": "Building Damage", "icon": "🏗️", "desc": "", "safety": ["building_damage"], "contacts": []},
}


def analyze_language(text, kb):
    """Everything the NLP layer can say about one message (no trained model needed)."""
    clauses = clause_spans(text)
    ents = run_ner(text)
    rule_hits, negated, mentions, spans = {}, {}, [], []
    for cat, terms in kb["rules"].items():
        hits = find_terms(text, terms, clauses)
        pos = [h for h in hits if not h["negated"]]
        neg = [h for h in hits if h["negated"]]
        if pos:
            rule_hits[cat] = uniq(h["text"] for h in pos)
            spans += [(h["start"], h["end"], "injury" if cat == "medical" else "hazard", CATEGORIES[cat]["title"]) for h in pos]
        if neg:
            negated[cat] = uniq(h["text"] for h in neg)
            spans += [(h["start"], h["end"], "negated", "absent (negated)") for h in neg]
        for h in hits:
            mentions.append({"mention": h["text"], "kind": CATEGORIES[cat]["title"],
                             "effect": "danger absent: ignored" if h["negated"] else "danger reported", "start": h["start"]})
    resources, skipped = find_resources(text, clauses)
    for r in skipped:
        spans.append((r["start"], r["end"], "negated", "resource not needed"))
        mentions.append({"mention": r["text"], "kind": r["label"], "effect": "resource not needed: ignored", "start": r["start"]})
    for r in resources:
        rule_hits.setdefault(r["category"], []).append(r["text"].lower())
        spans.append((r["start"], r["end"], "resource", r["label"]))
        effect = {"missing": "resource missing: need", "requested": "resource requested: need", "implied": "need implied"}[r["how"]]
        mentions.append({"mention": r["text"], "kind": r["label"], "effect": effect, "start": r["start"]})
    rule_hits = {c: uniq(v) for c, v in rule_hits.items()}
    injuries = find_terms(text, INJURY_TERMS + CONDITION_TERMS, clauses)
    inj_pos, inj_neg = uniq(h["text"] for h in injuries if not h["negated"]), uniq(h["text"] for h in injuries if h["negated"])
    people, counts, vulnerable, people_spans = find_people(text)
    requests, request_spans = find_requests(text, clauses)
    spans += people_spans + request_spans
    locations = extract_locations(text, ents)
    for e in ents:
        spans.append((e[0], e[1], {"Location": "loc", "Person": "per", "Organization": "org", "Date / time": "time", "Quantity": "qty"}[e[2]], e[2]))
    for l in locations:
        if l[4] == "PATTERN":
            spans.append((l[0], l[1], "loc", "Location"))
    intents, info_only = detect_intents(text, rule_hits, resources, inj_pos, requests)
    urgency_terms = {"critical": uniq(h["text"] for h in find_terms(text, CRITICAL_TERMS, clauses) if not h["negated"]),
                     "high": uniq(h["text"] for h in find_terms(text, HIGH_TERMS, clauses) if not h["negated"])}
    keywords = uniq([t for c, v in rule_hits.items() if c in HAZARD_TERMS for t in v] + inj_pos + [r["text"] for r in resources] +
                    urgency_terms["critical"])
    keywords = [k for k in keywords if not any(k != o and k in o for o in keywords)][:12]          # keep the longest phrase
    return {"clauses": [text[s:e].strip() for s, e in clauses], "entities": ents, "rule_hits": rule_hits, "negated": negated,
            "mentions": sorted({(m["start"], m["mention"]): m for m in mentions}.values(), key=lambda m: m["start"]),
            "resources": resources, "not_needed": uniq(r["label"] for r in skipped), "injuries": inj_pos, "injuries_negated": inj_neg,
            "people": people, "counts": counts, "vulnerable": vulnerable, "requests": requests, "locations": locations, "intents": intents,
            "info_only": info_only, "urgency_terms": urgency_terms, "keywords": keywords, "spans": merge_spans(spans)}

SPAN_LABELS = {"loc": "Location", "per": "Person", "org": "Organization", "time": "Date / time", "qty": "Quantity", "people": "Affected people",
               "injury": "Injury / condition", "hazard": "Emergency", "resource": "Resource", "request": "Requested help", "negated": "Negated (absent)"}


def highlight_html(text, spans):
    """The original message with extracted words and phrases highlighted."""
    out, pos = [], 0
    for s, e, cls, label in spans:
        out.append(html.escape(text[pos:s]))
        out.append(f"<mark class='hl hl-{cls}' title='{html.escape(label)}'>{html.escape(text[s:e])}</mark>")
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("$", "&#36;").replace("\n", "<br>")
