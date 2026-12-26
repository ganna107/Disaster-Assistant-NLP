"""
EmergencyAssist - AI-powered disaster response and emergency assistance system.

    python app.py --train            train all five models once (saves them to ./models)
    streamlit run app.py             start the web application
"""

import sys, html
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from preprocessing import DATA_DIR, pipeline_trace
from evaluation import dataset_stats, fig_bar, fig_grouped, show_fig
from model import get_models, load_results, train_all
from information_extraction import CATEGORIES, SPAN_LABELS, analyze_language, highlight_html, uniq
from assistance import CARD_ORDER, build_assistance, load_kb, search_contacts

CSS = """
<style>
:root{color-scheme:light;--navy:#0B1F3A;--navy2:#1B4079;--red:#D62839;--bg:#F3F6FB;--line:#DCE5F1;--text:#16263D;--muted:#5C6C84;--field-line:#C5D3E6;}
html, body, .stApp{font-family:"Segoe UI","Inter","Helvetica Neue",Arial,sans-serif;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .block-container{background:var(--bg);color:var(--text);}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stSidebar"], [data-testid="stStatusWidget"]{display:none !important;}
header[data-testid="stHeader"]{background:transparent;height:0;}
.block-container{max-width:1400px;padding-top:1rem;padding-bottom:2.5rem;padding-left:2rem;padding-right:2rem;}
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] p{color:var(--text) !important;}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p{color:var(--muted) !important;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4{color:var(--navy) !important;letter-spacing:-0.01em;}
.stApp a{color:var(--navy2);}

/* ---------- inputs: light fields with navy text (overrides Streamlit's dark theme) ---------- */
.stApp [data-baseweb="textarea"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="input"]{background:#FFFFFF !important;border:1px solid var(--field-line) !important;border-radius:14px !important;box-shadow:none !important;}
.stApp [data-baseweb="textarea"]:focus-within, .stApp [data-baseweb="input"]:focus-within{border-color:var(--navy2) !important;box-shadow:0 0 0 3px rgba(27,64,121,.16) !important;}
.stApp textarea, .stApp input{background:#FFFFFF !important;color:var(--text) !important;-webkit-text-fill-color:var(--text) !important;caret-color:var(--navy);border-radius:14px !important;}
.stApp textarea{font-size:1.05rem !important;line-height:1.55 !important;padding:.9rem 1rem !important;}
.stApp textarea::placeholder, .stApp input::placeholder{color:#7C8DA6 !important;-webkit-text-fill-color:#7C8DA6 !important;opacity:1 !important;}
.stApp [data-baseweb="select"] > div{background:#FFFFFF !important;border:1px solid var(--field-line) !important;border-radius:12px !important;color:var(--text) !important;}
.stApp [data-baseweb="select"] *{color:var(--text) !important;-webkit-text-fill-color:var(--text) !important;}
.stApp [data-baseweb="select"] svg{fill:var(--navy2) !important;}
.stApp [data-baseweb="select"] div{background-color:transparent !important;}
.stApp [data-baseweb="select"] > div{background-color:#FFFFFF !important;}
.stApp [data-baseweb="select"]:focus-within > div, .stApp [data-baseweb="base-input"]:focus-within{border-color:var(--navy2) !important;}
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], [data-baseweb="popover"] ul{background:#FFFFFF !important;color:var(--text) !important;border-radius:12px !important;}
[data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"]{background:#FFFFFF !important;color:var(--text) !important;}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [aria-selected="true"]{background:#EAF0FA !important;}
.field-label{font-size:.82rem;font-weight:700;color:var(--muted);letter-spacing:.04em;text-transform:uppercase;margin:.2rem 0 .35rem 0;}

/* ---------- buttons ---------- */
.stApp .stButton button, .stApp button[data-testid^="stBaseButton"]{width:100%;border-radius:12px;border:1px solid var(--line) !important;background:#FFFFFF !important;color:var(--navy) !important;font-weight:600;padding:.55rem 1rem;transition:all .15s ease;}
.stApp button p, .stApp button span, .stApp button [data-testid="stMarkdownContainer"]{color:inherit !important;}
.stApp [data-testid="stButton"], .stApp .stButton{width:100% !important;}
.stApp .stButton button, .stApp [data-testid="stButton"] button{width:100% !important;}
.stApp [data-testid="stElementContainer"]:has(> [data-testid="stButton"]){width:100% !important;}
.stApp [data-testid="stTextInput"] *:focus-within{border-color:var(--navy2) !important;}
.stApp .stButton button:hover{border-color:var(--navy2) !important;color:var(--navy2) !important;box-shadow:0 6px 16px rgba(11,31,58,.12);}
.stApp .stButton button[kind="primary"], .stApp button[data-testid="stBaseButton-primary"]{background:var(--red) !important;border-color:var(--red) !important;color:#FFFFFF !important;padding:.7rem 1.2rem;font-size:1.02rem;}
.stApp .stButton button[kind="primary"]:hover, .stApp button[data-testid="stBaseButton-primary"]:hover{background:#B91F2E !important;color:#FFFFFF !important;}
.stApp [class*="st-key-navon_"] button{background:var(--navy) !important;color:#FFFFFF !important;border-color:var(--navy) !important;}
.stApp [class*="st-key-navoff_"] button{background:transparent !important;border-color:transparent !important;color:var(--navy) !important;}
.brand{font-size:1.25rem;font-weight:800;color:var(--navy);padding-top:.35rem;white-space:nowrap;}
.brand span{color:var(--red);}

/* ---------- hero (home) ---------- */
.stApp .st-key-hero{background:linear-gradient(135deg,#0B1F3A 0%,#173A66 100%);border-radius:24px;padding:2rem 2.2rem 1.8rem 2.2rem;margin:.6rem 0 1.2rem 0;box-shadow:0 14px 34px rgba(11,31,58,.22);}
.stApp .st-key-hero h1{color:#FFFFFF !important;font-size:2.2rem;line-height:1.15;margin:0 0 .35rem 0;padding:0;}
.stApp .st-key-hero p{color:#D6E2F3 !important;font-size:1.02rem;margin-bottom:1rem;}
.stApp .st-key-hero button[data-testid="stBaseButton-primary"]{max-width:280px;}

/* ---------- category cards ---------- */
.stApp [class*="st-key-card"]{background:#FFFFFF;border:1px solid var(--line);border-radius:18px;padding:1rem 1rem .8rem 1rem;box-shadow:0 2px 8px rgba(11,31,58,.05);transition:all .15s ease;}
.stApp [class*="st-key-card"]:hover{box-shadow:0 10px 24px rgba(11,31,58,.14);transform:translateY(-2px);}
.stApp [class*="st-key-cardsel"]{border:2px solid var(--red);background:#FFF6F7;}
.cat-icon{font-size:2.3rem;line-height:1;}
.cat-title{font-weight:700;font-size:1.06rem;color:var(--navy);margin-top:.35rem;min-height:3.2rem;line-height:1.3;}
.cat-desc{color:var(--muted);font-size:.93rem;line-height:1.4;min-height:3.9rem;}
.divider{display:flex;align-items:center;gap:1rem;color:var(--muted);font-weight:600;margin:1.6rem 0 1rem 0;}
.divider::before, .divider::after{content:"";flex:1;height:1px;background:var(--line);}
.sec-title{font-size:1.3rem;font-weight:800;color:var(--navy);margin:1.5rem 0 .6rem 0;}
.page-title{font-size:1.9rem;font-weight:800;color:var(--navy);margin:.8rem 0 .2rem 0;letter-spacing:-0.01em;}
.sec-sub{color:var(--muted);margin:0 0 .8rem 0;}
.panel{background:#FFFFFF;border:1px solid var(--line);border-radius:18px;padding:1rem 1.25rem;margin-bottom:.9rem;box-shadow:0 2px 8px rgba(11,31,58,.05);}
.qc{background:#FFFFFF;border:1px solid var(--line);border-left:5px solid var(--navy);border-radius:14px;padding:.8rem 1rem;}
.qc .num{font-size:1.9rem;font-weight:800;color:var(--navy);line-height:1.1;} .qc .lbl{color:var(--muted);font-size:.85rem;}

/* ---------- results ---------- */
.urg{border-radius:18px;padding:1.1rem 1.4rem;margin-bottom:1rem;}
.stApp .urg, .stApp .urg div{color:#FFFFFF !important;}
.urg .lvl{font-size:1.7rem;font-weight:800;} .urg .why{opacity:.95;font-size:.92rem;}
.urg-Critical{background:linear-gradient(135deg,#B3121F,#D62839);} .urg-High{background:linear-gradient(135deg,#C2410C,#EA580C);}
.urg-Moderate{background:linear-gradient(135deg,#9A6B12,#C58B1B);} .urg-Low{background:linear-gradient(135deg,#1B4079,#2F5D9B);}
.chip{display:inline-block;background:#EAF0FA;color:var(--navy);border-radius:999px;padding:.25rem .8rem;margin:.15rem .25rem .15rem 0;font-size:.95rem;font-weight:600;}
.chip-red{background:#FDE7EA;color:#8A1320;} .chip-model{background:#FFFFFF;border:1px dashed #6F86A8;}
.badge{display:inline-block;border-radius:6px;padding:.1rem .5rem;margin-right:.3rem;font-size:.72rem;font-weight:700;letter-spacing:.02em;}
.stApp .badge.b-model{background:#0B1F3A;color:#FFFFFF !important;} .b-rule{background:#E8EDF5;color:#0B1F3A;border:1px solid #B8C6DC;}
.b-user{background:#FFFFFF;color:#0B1F3A;border:1.5px solid #0B1F3A;} .b-similarity{background:#F1F5F9;color:#5C6C84;border:1px dashed #94A3B8;}
.kv{display:flex;gap:1rem;padding:.55rem 0;border-bottom:1px solid #EEF2F8;} .kv:last-child{border-bottom:none;}
.kv .k{width:10.5rem;flex:none;color:var(--muted);font-size:.9rem;font-weight:700;padding-top:.3rem;} .kv .v{flex:1;}
.contact{background:#FFFFFF;border:1px solid var(--line);border-radius:16px;padding:.9rem 1.1rem;margin-bottom:.7rem;display:flex;justify-content:space-between;align-items:center;gap:1rem;}
.contact .who{font-weight:700;color:var(--navy);} .contact .scope{color:var(--muted);font-size:.92rem;}
.stApp .contact a.call{background:var(--navy);color:#FFFFFF !important;text-decoration:none;font-weight:800;font-size:1.4rem;border-radius:12px;padding:.35rem .9rem;white-space:nowrap;}
.stApp .contact a.call.red{background:var(--red);}
.instr{background:#FFFFFF;border:1px solid var(--line);border-radius:16px;padding:1rem 1.2rem;margin-bottom:.8rem;}
.instr ol, .panel ol{margin:.4rem 0 .5rem 1.1rem;padding:0;} .instr li, .panel li{margin-bottom:.3rem;}
.instr .src{font-size:.76rem;color:var(--muted);word-break:break-all;}
.warn{background:#FFF6F7;border:1px solid #F3C4CA;border-left:5px solid var(--red);border-radius:14px;padding:.8rem 1rem;color:#6B1019;margin:.5rem 0 1rem 0;font-size:.92rem;}
.stApp .warn, .stApp .warn div{color:#6B1019 !important;}
.note{color:var(--muted);font-size:.85rem;margin:.6rem 0;}
.msg{background:#FFFFFF;border:1px solid var(--line);border-radius:14px;padding:.9rem 1.1rem;line-height:1.9;font-size:1.02rem;}
.mono{background:#EEF3FA;border:1px solid var(--line);border-radius:12px;padding:.6rem .9rem;font-family:Consolas,"Courier New",monospace;font-size:.9rem;color:var(--navy);word-break:break-word;margin-bottom:.6rem;}
mark.hl{color:#16263D !important;border-radius:6px;padding:.1rem .3rem;}
.hl-loc{background:#D6E7FF;} .hl-per{background:#E6DDFA;} .hl-org{background:#D9F0EE;} .hl-time, .hl-qty{background:#E4EAF3;}
.hl-people{background:#EFE6FB;} .hl-injury{background:#FFD9DD;} .hl-hazard{background:#FFE9C2;} .hl-resource{background:#D9F2E1;}
.hl-request{background:#D9E6FA;border-bottom:2px solid #1B4079;} .hl-negated{background:#EEF1F5;color:#7A8AA0 !important;text-decoration:line-through;}
.legend{margin:.5rem 0 1rem 0;font-size:.8rem;color:var(--muted);}
.legend mark{margin-right:.4rem;}
.dir-card{background:#FFFFFF;border:1px solid var(--line);border-radius:18px;padding:1.1rem 1.2rem;margin-bottom:1rem;box-shadow:0 2px 8px rgba(11,31,58,.05);}
.dir-card .big{font-size:2rem;font-weight:800;color:var(--navy);} .dir-card .small{color:var(--muted);font-size:.8rem;}
.tag-best{display:inline-block;background:var(--red);color:#FFFFFF;border-radius:6px;padding:.05rem .5rem;font-size:.7rem;font-weight:700;margin-left:.4rem;}
.tbl{border-collapse:collapse;width:100%;background:#FFFFFF;border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:.95rem;margin-bottom:1rem;}
.tbl th{background:#EAF0FA;color:var(--navy);text-align:left;padding:.5rem .7rem;font-weight:700;border:none !important;}
.tbl td{padding:.45rem .7rem;border:none !important;border-top:1px solid #E6ECF5 !important;color:var(--text);background:#FFFFFF;}
.pipe{display:flex;flex-wrap:wrap;gap:.5rem;align-items:stretch;margin:.3rem 0 1rem 0;}
.pipe .box{background:#FFFFFF;border:1px solid var(--line);border-top:4px solid var(--navy);border-radius:12px;padding:.55rem .8rem;font-size:.85rem;font-weight:600;color:var(--navy);}
.pipe .box small{display:block;font-weight:400;color:var(--muted);}
.pipe .arrow{color:var(--red);font-weight:800;font-size:1.2rem;align-self:center;}
.footer{color:var(--muted);font-size:.8rem;text-align:center;margin-top:2.2rem;padding-top:1rem;border-top:1px solid var(--line);}

/* ---------- tabs and expanders ---------- */
.stApp [data-baseweb="tab"]{color:var(--muted) !important;background:transparent !important;font-weight:600;}
.stApp [data-baseweb="tab"][aria-selected="true"]{color:var(--navy) !important;}
.stApp [data-baseweb="tab-highlight"]{background:var(--red) !important;}
.stApp [data-baseweb="tab-border"]{background:var(--line) !important;}
.stApp [data-testid="stExpander"]{background:#FFFFFF;border:1px solid var(--line) !important;border-radius:14px;}
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] summary p, .stApp [data-testid="stExpander"] summary span{color:var(--navy) !important;font-weight:700;}
.stApp [data-testid="stExpander"] summary svg{fill:var(--navy) !important;}
.stApp [data-testid="stExpander"] details, .stApp [data-testid="stExpander"] details > summary, .stApp [data-testid="stExpanderDetails"]{background:#FFFFFF !important;color:var(--navy) !important;border-radius:14px;}
.stApp [data-testid="stExpander"] details > summary:hover{background:#F3F6FB !important;}
.stApp [data-testid="stSpinner"] *{color:var(--navy) !important;}
</style>
"""

SAFETY_NOTICE = ("EmergencyAssist does not replace official emergency services. In immediate danger, call the official emergency "
                 "number first. Urgency levels are automated estimates.")

PAGES = ["Home", "Get Assistance", "NLP Dashboard", "Emergency Directory"]

EXAMPLES = ["Our house was damaged by the flood. We have no clean water, and my mother is injured.",
            "There is no fire, but someone is injured and we are in Port Said.",
            "I have been robbed and a man is following me."]

PLACEHOLDER = "Describe what happened, who needs help, and what assistance you need..."


def H(text):
    return html.escape(str(text)).replace("$", "&#36;")


def md(markup):
    st.markdown(markup, unsafe_allow_html=True)


def chips(items, cls=""):
    return "".join(f"<span class='chip {cls}'>{H(i)}</span>" for i in items)


def kv(label, value_html):
    return f"<div class='kv'><div class='k'>{H(label)}</div><div class='v'>{value_html}</div></div>"


def note(message, warn=False):
    md(f"<div class='{'warn' if warn else 'note'}'>{message}</div>")


def show_table(df, index=False):
    md((df.rename_axis(None) if index else df).to_html(index=index, escape=True, classes="tbl", border=0))


def go(page):
    st.session_state.page = page


def reset_request():
    for k, v in {"result": None, "selected": None, "free_text": "", "extra_text": "", "notice": ""}.items():
        st.session_state[k] = v


def submit_text(text):
    """Analyse a free-text message and open the results. Returns False if the message is too short."""
    if len((text or "").split()) < 2:
        st.session_state.notice = "Please describe what is happening in a few words."
        return False
    st.session_state.notice = ""
    kb, (art, _) = load_kb(), get_models()
    with st.spinner("Analysing your message..."):
        st.session_state.result = build_assistance(text.strip(), None, art, art["best"] if art else None, kb)
    st.session_state.page = "Get Assistance"
    return True


def choose_category(cat):
    """Manual selection: contacts and instructions come straight from the knowledge base (no model needed)."""
    st.session_state.selected = cat
    st.session_state.result = build_assistance("", cat, None, None, load_kb())
    st.session_state.page = "Get Assistance"


def category_cards(prefix, selected=None):
    cols = st.columns(5)
    for i, cat in enumerate(CARD_ORDER):
        meta = CATEGORIES[cat]
        key = ("cardsel_" if cat == selected else "card_") + f"{prefix}_{cat}"
        with cols[i % 5]:
            with st.container(key=key):
                md(f"<div class='cat-icon'>{meta['icon']}</div><div class='cat-title'>{H(meta['title'])}</div><div class='cat-desc'>{H(meta['desc'])}</div>")
                if st.button("Select", key=f"btn_{prefix}_{cat}"):
                    choose_category(cat)
                    st.rerun()


def message_box(key, height):
    st.text_area("Enter your problem here", key=key, label_visibility="collapsed", placeholder=PLACEHOLDER, height=height)
    if st.session_state.get("notice"):
        note(H(st.session_state.notice), warn=True)


def navigation():
    cols = st.columns([2, 1, 1.3, 1.4, 1.6])
    cols[0].markdown("<div class='brand'>🛟 Emergency<span>Assist</span></div>", unsafe_allow_html=True)
    for i, page in enumerate(PAGES):
        with cols[i + 1]:
            with st.container(key=f"{'navon' if st.session_state.page == page else 'navoff'}_{i}"):
                st.button(page, key=f"nav_{i}", on_click=go, args=(page,))


def footer():
    md(f"<div class='footer'>{H(SAFETY_NOTICE)}</div>")


def contact_card_html(c, red=False):
    return (f"<div class='contact'><div><div class='who'>{H(c['authority'])}</div><div class='scope'>{H(c['scope'])}</div></div>"
            f"<a class='call{' red' if red else ''}' href='tel:{H(c['hotline'])}'>{H(c['hotline'])}</a></div>")


def page_home(kb):
    with st.container(key="hero"):
        md("<h1>Describe your emergency</h1><p>Tell us what happened. We identify what you need and show who to contact.</p>")
        message_box("home_text", 120)
        if st.button("Analyze My Situation", key="home_go", type="primary"):
            if submit_text(st.session_state.get("home_text", "")):
                st.rerun()
    md("<div class='divider'>Or select an emergency type</div>")
    category_cards("home")
    md("<div class='sec-title'>Emergency numbers</div>")
    quick = [kb["contacts"][c] for c in ("general", "security", "medical", "fire") if c in kb["contacts"]]
    for col, c in zip(st.columns(max(1, len(quick))), quick):
        col.markdown(f"<div class='qc'><div class='num'>{H(c['hotline'])}</div><div class='lbl'>{H(c['authority'])}</div></div>", unsafe_allow_html=True)


def understanding_rows(res):
    """Only the information that was actually found in the message."""
    a, rows = res["analysis"], []
    if a:
        if a["intents"]:
            rows.append(kv("Intent", chips(a["intents"])))
        if a["people"] or a["counts"]:
            rows.append(kv("Affected people", chips(a["people"] + a["counts"])))
        if a["locations"]:
            rows.append(kv("Location", chips(uniq([l[3] for l in a["locations"]]))))
        when = uniq([e[3] for e in a["entities"] if e[2] == "Date / time"])
        if when:
            rows.append(kv("When", chips(when)))
        if a["injuries"]:
            rows.append(kv("Injuries / conditions", chips(a["injuries"], "chip-red")))
        if a["requests"]:
            rows.append(kv("Requested assistance", chips(a["requests"])))
    if res["needs"] or res["model_needs"]:
        rows.append(kv("Needs identified", chips(res["needs"]) + chips(res["model_needs"], "chip-model")))
    if a and a["keywords"]:
        rows.append(kv("Key phrases", chips(a["keywords"])))
    return rows


def render_text_analysis(res):
    a = res["analysis"]
    md("<div class='note'>How your message was understood</div>")
    md(f"<div class='msg'>{highlight_html(res['text'], a['spans'])}</div>")
    used = sorted({s[2] for s in a["spans"]})
    md("<div class='legend'>" + "".join(f"<mark class='hl hl-{c}'>{SPAN_LABELS[c]}</mark>" for c in used) + "</div>")
    st.markdown("**Model predictions** (trained classifier)")
    if res["model_name"]:
        hits = ", ".join(f"{l.replace('_', ' ')} ({s:.0%})" for l, s in a["model_hits"]) or "none above the threshold"
        note(f"{H(res['model_name'])} · threshold {a['threshold']} · predicted: {H(hits)}")
        if res["suppressed"]:
            note("Ignored because the message negates them: " + H(", ".join(res["suppressed"])))
        if a["model_error"]:
            note(H(a["model_error"]), warn=True)
    else:
        note("No trained model was loaded for this analysis; rule-based language analysis was used.")
    st.markdown("**Extracted information** (spaCy entities and patterns)")
    if a["entities"]:
        show_table(pd.DataFrame([{"Text": e[3], "Type": e[2], "spaCy label": e[4]} for e in a["entities"]]))
    elif a["spacy_error"]:
        note(H(a["spacy_error"]))
    else:
        note("No named entities found.")
    st.markdown("**Rule-based detection**")
    if a["mentions"]:
        show_table(pd.DataFrame([{"Mention": m["mention"], "Detected as": m["kind"], "Interpretation": m["effect"]} for m in a["mentions"]]))
    else:
        note("No emergency phrases matched.")


def render_result(res, kb):
    urg = res["urgency"]
    head, back = st.columns([4, 1], vertical_alignment="center")
    head.markdown("<div class='page-title'>Your assistance</div>", unsafe_allow_html=True)
    back.button("New request", key="new_top", on_click=reset_request)
    md(f"<div class='urg urg-{urg['level']}'><div>Estimated urgency</div><div class='lvl'>{urg['level']}</div>"
       f"<div class='why'>{H(' · '.join(urg['reasons']))}</div></div>")
    if res["uncertain"]:
        md("<div class='warn'><b>I could not confidently identify the situation.</b> I will not guess. If anyone is in danger, contact "
           "the emergency number below, or browse the Emergency Directory and choose manually. Never assume a situation is safe.</div>")
        possible = [CATEGORIES[c]["title"] for c in res["categories"]]
        if possible:
            note("Weak possible match (text similarity only): " + H(", ".join(possible)))
    left, right = st.columns([1.2, 1])
    with left:
        md("<div class='sec-title'>Detected emergency</div>")
        names = {"model": "NLP MODEL", "rule": "RULE-BASED", "user": "SELECTED BY YOU", "similarity": "KB SIMILARITY"}
        for cat in res["categories"]:
            badges = "".join(f"<span class='badge b-{s}'>{names[s]}</span>" for s in dict.fromkeys(s for s, _ in res["evidence"][cat]))
            md(f"<div class='panel' style='padding:.7rem 1.1rem;margin-bottom:.6rem'><div class='cat-title' style='min-height:0;margin:0 0 .2rem 0'>"
               f"{CATEGORIES[cat]['icon']} {H(CATEGORIES[cat]['title'])}</div>{badges}</div>")
        rows = understanding_rows(res)
        if rows:
            md("<div class='sec-title'>What we understood</div><div class='panel'>" + "".join(rows) + "</div>")
    with right:
        md("<div class='sec-title'>Emergency contacts</div>")
        md("".join(contact_card_html(c, red=(i == 0 and urg["index"] >= 2)) for i, c in enumerate(res["contacts"])))
    md("<div class='sec-title'>Safety instructions</div>")
    if res["instructions"]:
        for title, e in res["instructions"]:
            steps = "".join(f"<li>{H(s)}</li>" for s in e["instructions"])
            md(f"<div class='instr'><div class='cat-title' style='min-height:0'>{H(title)}</div><ol>{steps}</ol><div class='src'>Source: "
               f"<a href='{H(e['source_url'])}' target='_blank'>{H(e['source_url'])}</a> · {H(e['review_status'])} · checked {H(e['checked_date'])}</div></div>")
    else:
        note("The knowledge base has no safety instructions for this situation. Follow the guidance of local authorities and emergency dispatchers.")
    md("<div class='sec-title'>Recommended next steps</div>")
    steps = []
    if urg["index"] >= 2 or res["uncertain"]:
        steps.append(H(kb["safety"]["notice"]))
    if res["contacts"][:3]:
        steps.append("Contact " + "; ".join(f"<b>{H(c['authority'])}</b> on <b>{H(c['hotline'])}</b>" for c in res["contacts"][:3]) + ".")
    if res["instructions"]:
        steps.append("Follow the safety instructions above while you wait for help.")
    if res["needs"]:
        steps.append("Tell the responders about: " + H(", ".join(res["needs"])) + ".")
    if res["uncertain"]:
        steps.append(H(kb["safety"]["fallback"]))
    md("<div class='panel'><ol>" + "".join(f"<li>{s}</li>" for s in steps) + "</ol></div>")
    if res["analysis"]:
        with st.expander("Text Analysis", expanded=True):
            render_text_analysis(res)
    if not res["text"]:
        with st.expander("Add details about your situation (optional)"):
            extra = st.text_area("Details", key="extra_text", label_visibility="collapsed", placeholder=PLACEHOLDER, height=100)
            if st.button("Update analysis", key="refine"):
                art, _ = get_models()
                with st.spinner("Analysing your message..."):
                    st.session_state.result = build_assistance(extra, res["selected"], art, art["best"] if art else None, kb)
                st.rerun()
    st.button("Start a new emergency request", key="new_bottom", on_click=reset_request)


def page_assist(kb):
    if st.session_state.get("result"):
        render_result(st.session_state.result, kb)
        return
    art, model_msg = get_models()
    md("<div class='page-title'>Describe Your Emergency</div>")
    md("<div class='field-label'>Enter your problem here</div>")
    message_box("free_text", 150)
    if st.button("Analyze My Situation", key="assist_go", type="primary"):
        if submit_text(st.session_state.get("free_text", "")):
            st.rerun()
    st.caption("Try an example:")
    for col, ex in zip(st.columns(3), EXAMPLES):
        col.button(ex[:46] + "…", key=f"ex_{EXAMPLES.index(ex)}", on_click=st.session_state.update, kwargs={"free_text": ex})
    if art is None:
        note("Trained models are not available, so language analysis uses rules only. " + H(model_msg))
    md("<div class='divider'>Or select an emergency type</div>")
    category_cards("assist", selected=st.session_state.get("selected"))


def page_dashboard(kb):
    results = load_results()
    md("<div class='page-title'>NLP Analysis & Model Performance</div><div class='sec-sub'>Real outputs of the implemented functions and the trained models.</div>")
    tabs = st.tabs(["Dataset", "Model comparison", "Training curves", "NLP pipeline"])
    with tabs[0]:
        try:
            ds = dataset_stats()
        except Exception as e:
            note(f"Could not load the datasets from {H(DATA_DIR)}: {H(e)}", warn=True)
        else:
            for col, (k, n) in zip(st.columns(4), list(ds["sizes"].items()) + [("labels", ds["n_labels"])]):
                col.markdown(f"<div class='qc'><div class='num'>{n:,}</div><div class='lbl'>{k.capitalize()}</div></div>", unsafe_allow_html=True)
            pos = ds["pos"].sort_values("train", ascending=False)
            c1, c2 = st.columns(2)
            with c1:
                show_fig(fig_bar(pos.index, pos["train"], "Positive examples per label (train; 5 rarest in red)", highlight=list(pos.sort_values("train").index[:5])))
            with c2:
                L = ds["lengths"]
                fig, ax = plt.subplots(figsize=(7, 3.6))
                ax.hist(L[L <= L.quantile(0.99)], bins=40, color="#0B1F3A")
                ax.set_title("Message length, words (train, up to the 99th percentile)", fontsize=11, loc="left", color="#0B1F3A", fontweight="bold")
                ax.spines[["top", "right"]].set_visible(False)
                fig.tight_layout()
                show_fig(fig)
                show_table(L.describe().round(1).rename("words per message").to_frame(), index=True)
            show_table(pos.rename(columns=str.capitalize), index=True)
    with tabs[1]:
        if not results:
            note("Saved evaluation results (results.json) were not found. Run `python app.py --train` once to create them.", warn=True)
        else:
            note(f"Best model by validation micro-F1: <b>{H(results['best_model'])}</b> · thresholds tuned on validation · test set used once for the final evaluation · trained {H(results['created'])}")
            rows = [{"Model": m, "Features": v["features"], "Threshold": v["threshold"], "Val micro-F1": v["val"]["micro_f1"],
                     **{n: v["test"][k] for n, k in [("Micro F1", "micro_f1"), ("Macro F1", "macro_f1"), ("Micro precision", "micro_precision"),
                        ("Micro recall", "micro_recall"), ("Macro precision", "macro_precision"), ("Macro recall", "macro_recall"),
                        ("Hamming loss", "hamming_loss")]}} for m, v in results["models"].items()]
            df = pd.DataFrame(rows).set_index("Model").round(4)
            st.markdown("**Test-set results (final evaluation)**")
            show_table(df, index=True)
            c1, c2 = st.columns(2)
            with c1:
                show_fig(fig_grouped(df[["Micro F1", "Macro F1"]], "F1-score on the test set"))
                show_fig(fig_grouped(df[["Hamming loss"]], "Hamming loss (lower is better)"))
            with c2:
                show_fig(fig_grouped(df[["Micro precision", "Micro recall", "Macro precision", "Macro recall"]], "Precision and recall"))
                f1s = pd.Series(results["models"][results["best_model"]]["per_label_f1_test"]).sort_values()
                show_fig(fig_bar(f1s.index, f1s.values, f"Per-label F1 on test: {results['best_model']}", color="#2F5D9B"))
            st.markdown("**Classical feature experiments (validation only)**")
            show_table(pd.DataFrame(results["experiments"]).round(4))
    with tabs[2]:
        if results:
            for kind in ("LSTM", "BiLSTM"):
                h = results["models"][kind]["history"]
                acc = next(k for k in h if k.endswith("accuracy") and not k.startswith("val_"))
                epochs = range(1, len(h["loss"]) + 1)
                c1, c2 = st.columns(2)
                for col, (train_key, title) in zip((c1, c2), (("loss", "binary cross-entropy loss"), (acc, "binary accuracy"))):
                    fig, ax = plt.subplots(figsize=(6, 3.2))
                    ax.plot(epochs, h[train_key], marker="o", color="#0B1F3A", label="training")
                    ax.plot(epochs, h["val_" + train_key], marker="o", color="#D62839", label="validation")
                    ax.set_title(f"{kind}: {title}", fontsize=11, loc="left", color="#0B1F3A", fontweight="bold")
                    ax.set_xlabel("epoch")
                    ax.legend(frameon=False)
                    ax.spines[["top", "right"]].set_visible(False)
                    fig.tight_layout()
                    with col:
                        show_fig(fig)
                st.caption(f"{kind} stopped after {len(h['loss'])} epochs (early stopping on validation loss, best weights restored).")
        else:
            note("Saved training history (results.json) was not found. Run `python app.py --train` once to create it.", warn=True)
    with tabs[3]:
        def box(t, s):
            return f"<div class='box'>{t}<small>{s}</small></div>"
        arrow = "<div class='arrow'>→</div>"
        md("<b>1 · Text preprocessing</b><div class='pipe'>" + arrow.join([
            box("Raw message", "unstructured text"), box("Normalize", "lowercase · HTML/URLs · contractions"), box("Tokenize", "words, numbers, decimals"),
            box("Stopwords", "negations & emergency words kept"), box("Lemmatize", "WordNet")]) + "</div>")
        md("<b>2 · Language understanding</b><div class='pipe'>" + arrow.join([
            box("Named entities", "spaCy: places, people, dates, quantities"), box("Information extraction", "people · injuries · resources · requests"),
            box("Context & negation", "absent danger vs missing resource"), box("Intent rules", "multi-intent")]) + "</div>")
        md("<b>3 · Matching and classification</b><div class='pipe'>" + arrow.join([
            box("Synonyms + lemmas", "query expansion"), box("TF-IDF cosine similarity", "message vs knowledge base"),
            box("BoW / TF-IDF (1-2 grams)", "LR · Linear SVM · Naive Bayes"), box("Embedding + LSTM / BiLSTM", "sigmoid, 34 labels")]) + "</div>")
        md("<b>4 · Structured output</b><div class='pipe'>" + arrow.join([
            box("Emergency categories & needs", "model + rules + similarity"), box("Urgency estimate", "keywords, categories, vulnerable people"),
            box("Contacts & safety instructions", "separate knowledge base")]) + "</div>")
        st.markdown("**Live example (actual function outputs)**")
        sample = EXAMPLES[0]
        a = analyze_language(sample, kb)
        tr = pipeline_trace(sample)
        show_table(pd.DataFrame([
            {"Stage": "Raw text", "Output": sample}, {"Stage": "Normalized", "Output": tr["normalized"]},
            {"Stage": "Tokens", "Output": " | ".join(tr["tokens"])}, {"Stage": "After stopword removal + lemmatization", "Output": tr["ml"]},
            {"Stage": "Entities", "Output": ", ".join(f"{e[3]} ({e[2]})" for e in a["entities"]) or "none"},
            {"Stage": "Extracted", "Output": f"people: {', '.join(a['people'])}; injuries: {', '.join(a['injuries'])}; resources: {', '.join(uniq(r['label'] for r in a['resources']))}"},
            {"Stage": "Intents", "Output": ", ".join(a["intents"])}]))


def page_directory(kb):
    md("<div class='page-title'>Emergency Directory</div><div class='sec-sub'>Search by service, hotline number or situation, for example “police”, “robbery”, “gas leak” or “123”.</div>")
    df = kb["contacts_df"]
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Search", key="dir_query", label_visibility="collapsed", placeholder="Search emergency contacts...")
    kind = c2.selectbox("Emergency type", ["All"] + sorted(df["category"]), format_func=lambda x: x.replace("_", " ").title(), label_visibility="collapsed")
    if query.strip():
        results, corrections = search_contacts(query, kb)
        if corrections:
            note("Showing results for: " + H(", ".join(f"{b}" for b in corrections.values())))
    else:
        results = [(r, 0.0, []) for r in df.to_dict("records")]
    if kind != "All":
        results = [r for r in results if r[0]["category"] == kind]
    if not results:
        note("No contact matches your search. Try another word, a hotline number, or choose a type.")
    for col, (i, (r, score, reasons)) in zip(st.columns(2) * max(1, len(results)), enumerate(results)):
        kw = "".join(f"<span class='chip'>{H(k)}</span>" for k in r["keywords"].split("|") if k)
        links = " · ".join(f"<a href='{H(u)}' target='_blank'>source {n}</a>" for n, u in enumerate([r["source_url"], r["additional_source_url"]], 1) if u)
        best = "<span class='tag-best'>Best match</span>" if query.strip() and i == 0 else ""
        why = f"<div class='small'>Matched on: {H(', '.join(reasons))}</div>" if reasons else ""
        col.markdown(f"<div class='dir-card'><div class='cat-title' style='min-height:0'>{H(r['authority'])}{best}</div>"
                     f"<div class='big'><a href='tel:{H(r['hotline'])}' style='text-decoration:none;color:inherit'>{H(r['hotline'])}</a></div>"
                     f"<div class='cat-desc' style='min-height:0;margin-bottom:.4rem'>{H(r['scope'])}</div>{kw}{why}"
                     f"<div class='small'>{H(r['country'])} · {H(r['category'].replace('_', ' '))} · checked {H(r['checked_date'])}<br>{links}</div></div>",
                     unsafe_allow_html=True)


def run_app():
    st.set_page_config(page_title="EmergencyAssist", page_icon="🛟", layout="wide", initial_sidebar_state="collapsed")
    md(CSS)
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("result", None)
    try:
        kb = load_kb()
    except Exception as e:
        st.error(f"Could not load the knowledge base from DATA_DIR = {DATA_DIR}\n\n{e}\n\nEdit DATA_DIR at the top of preprocessing.py.")
        st.stop()
    navigation()
    page = st.session_state.page
    if page == "Home":
        page_home(kb)
    elif page == "Get Assistance":
        page_assist(kb)
    elif page == "NLP Dashboard":
        page_dashboard(kb)
    else:
        page_directory(kb)
    footer()


def main():
    if "--train" in sys.argv:
        epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 15
        train_all(epochs)
        return
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is not None:
        run_app()
    else:
        print("Train the models once:   python app.py --train\nStart the application:   streamlit run app.py")

if __name__ == "__main__":
    main()
