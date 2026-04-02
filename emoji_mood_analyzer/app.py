import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter

from model.train import train, EMOJI_SENTIMENT
from model.predict import load_model, predict, check_wellbeing, MOOD_META
from model.sarcasm import load_sarcasm_model, detect_sarcasm, train_sarcasm_model

# ─── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Mood Analyzer", page_icon="😊", layout="wide")

st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #fafaf8; }
  .mood-result {
      padding: 1.4rem 1.8rem; border-radius: 16px;
      margin: 1rem 0; font-size: 1.1rem;
  }
  .emoji-card {
      text-align: center; padding: 10px 6px;
      border-radius: 12px; margin-bottom: 8px;
  }
  .pill {
      display: inline-block; padding: 3px 12px;
      border-radius: 20px; font-size: 0.78rem;
      margin: 2px; font-weight: 600;
  }
  div[data-testid="stMetricValue"] { font-size: 1.6rem; }
  h1 { font-size: 1.7rem !important; }
  h2 { font-size: 1.2rem !important; }
</style>
""", unsafe_allow_html=True)

# ─── Load models (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Setting up models...")
def load_models():
    data = "data/real_data_sample.csv" if os.path.exists("data/real_data_sample.csv") else "data/sample_data.csv"
    mood_path  = "model/artifacts/model.pkl"
    sarc_path  = "model/artifacts/sarcasm_model.pkl"
    if not os.path.exists(mood_path):
        train(data)
    art = load_model(mood_path)
    sar = load_sarcasm_model() if os.path.exists(sarc_path) else train_sarcasm_model()
    return art, sar

artifacts, sarcasm_model = load_models()

# ─── Session state ────────────────────────────────────────────────────────────
if "history"      not in st.session_state: st.session_state.history      = []
if "prefill"      not in st.session_state: st.session_state.prefill      = ""
if "auto_analyze" not in st.session_state: st.session_state.auto_analyze = False

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 😊 Mood Analyzer")
    st.caption("Type anything — we detect your mood instantly.")
    st.divider()

    st.markdown("**Try a sample**")
    SAMPLES = {
        "😊 Happy":    "Got promoted today!! 😊🎉✨",
        "😢 Sad":      "Missing everyone so much lately 😢💔",
        "😡 Angry":    "They lied to my face again 😡🤬",
        "😨 Scared":   "Waiting for test results 😰😨",
        "😲 Shocked":  "Wait WHAT double salary offer?! 😲🤯",
        "🤢 Disgusted":"That behaviour is disgusting 🤮😒",
        "🙄 Sarcastic":"Oh GREAT, another Monday 😒 how wonderful",
    }
    for label, txt in SAMPLES.items():
        if st.button(label, use_container_width=True, key=label):
            st.session_state.prefill = txt
            st.session_state.auto_analyze = True
            st.rerun()

    st.divider()
    total = len(st.session_state.history)
    if total:
        moods = [r["predicted_mood"] for r in st.session_state.history]
        top   = Counter(moods).most_common(1)[0][0]
        st.metric("Analyses done", total)
        st.metric("Your top mood", top.capitalize())
        if st.button("🗑 Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()


# ─── Main ─────────────────────────────────────────────────────────────────────
st.markdown("# 😊 Emoji-Based Mood Analyzer")
st.caption("Paste any text with emojis — get instant mood detection, sarcasm check, and emoji breakdown.")

tab_analyze, tab_trends, tab_battle, tab_batch = st.tabs([
    "🔍 Analyze", "📈 My Mood Trends", "⚔️ Emoji Battle", "📂 Batch Analyze"
])


# ════════════════════════════════════════════════════════
# TAB 1 — Analyze
# ════════════════════════════════════════════════════════
with tab_analyze:
    # Grab prefill value then clear it so next rerun starts fresh
    _prefill = st.session_state.prefill
    if _prefill:
        st.session_state.prefill = ""

    user_text = st.text_area(
        "", value=_prefill,
        height=110, placeholder="Type something with emojis... e.g.  Best day ever 🎉😊✨",
        label_visibility="collapsed",
        key="main_input",
    )

    # Auto-analyze fires when a sidebar sample was clicked
    _auto = st.session_state.auto_analyze
    if _auto:
        st.session_state.auto_analyze = False

    go = st.button("Analyze mood ➜", type="primary", use_container_width=False)

    if (go or _auto) and user_text.strip():
        result = predict(user_text, artifacts)
        sarc   = detect_sarcasm(user_text, sarcasm_model)
        result["sarcasm"] = sarc
        st.session_state.history.append(result)

        mood = result["predicted_mood"]
        conf = result["confidence"]
        meta = MOOD_META.get(mood, {"color":"#888","bg":"#f0f0f0","icon":"🤔"})

        # ── Result card ──
        sarc_tag = (
            f'<span class="pill" style="background:#fff3cd;color:#856404">🙄 Sarcasm {sarc["confidence"]:.0f}%</span>'
            if sarc["is_sarcastic"] else
            f'<span class="pill" style="background:#d1e7dd;color:#0a3622">✓ Sincere</span>'
        )
        st.markdown(f"""
        <div class="mood-result" style="background:{meta['bg']};border-left:6px solid {meta['color']}">
            <span style="font-size:2.8rem">{meta['icon']}</span>
            <span style="font-size:1.7rem;font-weight:700;color:{meta['color']};margin-left:10px">
                {mood.capitalize()}
            </span>
            <span style="color:#666;margin-left:8px">{conf:.0f}% confident</span>
            &nbsp;&nbsp;{sarc_tag}
        </div>
        """, unsafe_allow_html=True)

        # Sarcasm signals
        if sarc["is_sarcastic"] and sarc["signals"]:
            pills = "".join(
                f'<span class="pill" style="background:#fff3cd;color:#856404">{s}</span>'
                for s in sarc["signals"]
            )
            st.markdown(f"**Why sarcasm?** &nbsp; {pills}", unsafe_allow_html=True)

        col_bar, col_emojis = st.columns([3, 2])

        # Confidence bars
        with col_bar:
            probs = result["all_probabilities"]
            ms    = sorted(probs, key=probs.get, reverse=True)
            fig, ax = plt.subplots(figsize=(5, 2.6))
            clrs  = [MOOD_META.get(m,{}).get("color","#ccc") for m in ms]
            bars  = ax.barh(ms, [probs[m] for m in ms], color=clrs, height=0.55)
            ax.bar_label(bars, fmt="%.0f%%", padding=4, fontsize=9)
            ax.set_xlim(0, 118)
            ax.invert_yaxis()
            ax.spines[["top","right","left"]].set_visible(False)
            ax.tick_params(left=False)
            ax.set_title("Confidence per mood", fontsize=10, pad=6)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Emoji breakdown
        with col_emojis:
            bd = result["emoji_breakdown"]
            if bd:
                st.markdown("**Emoji signals detected**")
                for item in bd[:5]:
                    mc = MOOD_META.get(item["mood_signal"],{}).get("color","#888")
                    st.markdown(f"""
                    <div style="display:flex;align-items:center;gap:10px;
                                padding:7px 12px;margin-bottom:6px;
                                background:#f8f9fa;border-radius:10px">
                        <span style="font-size:1.6rem">{item['emoji']}</span>
                        <div>
                            <div style="font-size:0.75rem;color:#777">{item['name'][:26]}</div>
                            <div style="font-size:0.82rem;font-weight:600;color:{mc}">
                                signals {item['mood_signal']} · {item['weight']}
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No emoji signals found — mood detected from text alone.")

        # Quick stats row
        ef = result["emoji_features"]
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Emojis found",    ef["emoji_count"])
        c2.metric("Unique emojis",   ef["unique_emojis"])
        c3.metric("Emoji density",   ef["emoji_density"])
        c4.metric("Sentiment score", ef["sentiment_score"])

        # Well-being nudge
        mood_seq = [r["predicted_mood"] for r in st.session_state.history]
        wb = check_wellbeing(mood_seq)
        if wb["alert"]:
            st.warning(f"💛 Noticed a streak of {wb['streak']} negative entries. Take a break — you deserve it.")

    elif go:
        st.warning("Type something first!")


# ════════════════════════════════════════════════════════
# TAB 2 — My Mood Trends
# ════════════════════════════════════════════════════════
with tab_trends:
    history = st.session_state.history

    if len(history) < 2:
        st.info("Analyze at least 2 texts in the Analyze tab — your mood journey will appear here.")
    else:
        mood_seq = [r["predicted_mood"] for r in history]
        conf_seq = [r["confidence"]     for r in history]
        sarc_seq = [r.get("sarcasm",{}).get("is_sarcastic", False) for r in history]

        # Timeline bubbles
        st.markdown("**Your mood journey**")
        n_show = min(len(history), 12)
        cols   = st.columns(n_show)
        for i, r in enumerate(history[-n_show:]):
            m    = r["predicted_mood"]
            meta = MOOD_META.get(m, {"icon":"?","color":"#888","bg":"#eee"})
            flag = "🙄" if r.get("sarcasm",{}).get("is_sarcastic") else ""
            with cols[i]:
                st.markdown(f"""
                <div class="emoji-card" style="background:{meta['bg']}">
                    <div style="font-size:1.6rem">{meta['icon']}{flag}</div>
                    <div style="font-size:0.6rem;font-weight:700;color:{meta['color']}">{m.upper()}</div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()
        col_l, col_r = st.columns(2)

        # Confidence line chart
        with col_l:
            st.markdown("**Confidence over time**")
            c_cols = [MOOD_META.get(m,{}).get("color","#aaa") for m in mood_seq]
            fig, ax = plt.subplots(figsize=(6, 3.2))
            for i in range(len(conf_seq)-1):
                ax.plot([i,i+1],[conf_seq[i],conf_seq[i+1]], color=c_cols[i], lw=2)
            ax.scatter(range(len(conf_seq)), conf_seq, c=c_cols, s=60, zorder=5)
            for i, s in enumerate(sarc_seq):
                if s:
                    ax.annotate("🙄",(i,conf_seq[i]), textcoords="offset points",
                                xytext=(0,9), ha="center", fontsize=10)
            ax.set_ylim(0,115); ax.set_xlabel("Entry"); ax.set_ylabel("Confidence %")
            ax.spines[["top","right"]].set_visible(False)
            patches = [mpatches.Patch(color=MOOD_META[m]["color"],label=m)
                       for m in MOOD_META if m in mood_seq]
            ax.legend(handles=patches, fontsize=8, loc="lower right")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Donut
        with col_r:
            st.markdown("**Mood split (last 10)**")
            w_moods = mood_seq[-10:]
            counts  = Counter(w_moods)
            clrs    = [MOOD_META.get(m,{}).get("color","#aaa") for m in counts]
            fig, ax = plt.subplots(figsize=(4.5, 3.2))
            ax.pie(counts.values(), labels=counts.keys(), colors=clrs,
                   autopct="%1.0f%%", startangle=140,
                   wedgeprops={"width":0.55}, textprops={"fontsize":9})
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # Stats
        sarc_pct = sum(sarc_seq)/len(sarc_seq)*100
        wb = check_wellbeing(mood_seq)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Total entries",     len(history))
        c2.metric("Sarcasm rate",      f"{sarc_pct:.0f}%")
        c3.metric("Negative streak",   wb["streak"])
        c4.metric("Dominant mood",     wb["dominant_recent_mood"].capitalize())
        if wb["alert"]:
            st.warning(f"💛 {wb['message']}")

        # Log table — clean
        st.markdown("**Full log**")
        rows = []
        for i, r in enumerate(history):
            m = r["predicted_mood"]
            rows.append({
                "#":         i+1,
                "Text":      r["text"][:60]+("…" if len(r["text"])>60 else ""),
                "Mood":      f"{MOOD_META.get(m,{}).get('icon','?')} {m.capitalize()}",
                "Confidence":f"{r['confidence']:.0f}%",
                "Sarcasm":   "🙄 Yes" if r.get("sarcasm",{}).get("is_sarcastic") else "No",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════
# TAB 3 — Emoji Battle
# ════════════════════════════════════════════════════════
with tab_battle:

    # ── Battle state ──────────────────────────────────────
    BATTLE_ROUNDS = [
        {
            "mood": "joy",
            "question": "Which emoji screams pure JOY?",
            "options": ["😊","🥳","😂","🎉","✨","🙌"],
        },
        {
            "mood": "sadness",
            "question": "Which emoji hits SADNESS the hardest?",
            "options": ["😢","💔","😭","😞","😔","🥺"],
        },
        {
            "mood": "anger",
            "question": "Which emoji is the angriest of all?",
            "options": ["😡","🤬","😤","💢","😠","👊"],
        },
        {
            "mood": "fear",
            "question": "Which emoji gives you the most FEAR?",
            "options": ["😱","😰","😨","🫨","😳","👻"],
        },
        {
            "mood": "surprise",
            "question": "Which emoji nails total SURPRISE?",
            "options": ["😲","🤯","😮","🫢","😯","🎊"],
        },
        {
            "mood": "disgust",
            "question": "Which emoji is the most DISGUSTING?",
            "options": ["🤢","🤮","😒","🙄","😖","💀"],
        },
    ]

    if "battle_round"  not in st.session_state: st.session_state.battle_round  = 0
    if "battle_votes"  not in st.session_state: st.session_state.battle_votes  = {}
    if "battle_done"   not in st.session_state: st.session_state.battle_done   = False
    if "battle_picked" not in st.session_state: st.session_state.battle_picked = None
    if "battle_result" not in st.session_state: st.session_state.battle_result = None

    total_rounds = len(BATTLE_ROUNDS)
    cur_round    = st.session_state.battle_round

    # ── Results screen ────────────────────────────────────
    if st.session_state.battle_done:
        votes  = st.session_state.battle_votes
        result = st.session_state.battle_result  # mood model prediction of chosen emojis

        st.markdown("""
        <div style="text-align:center;padding:1.5rem 0 0.5rem">
            <div style="font-size:3rem">🏆</div>
            <div style="font-size:1.6rem;font-weight:700">Your Emoji Battle Results</div>
            <div style="color:#888;font-size:0.9rem">Here's what your emoji choices say about you</div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # Show chosen emoji + model verdict per round
        cols = st.columns(3)
        for i, (mood, chosen) in enumerate(votes.items()):
            meta     = MOOD_META.get(mood, {"color":"#888","bg":"#eee","icon":"?"})
            verdict  = predict(chosen, artifacts)
            detected = verdict["predicted_mood"]
            match    = detected == mood
            badge_bg = "#d1e7dd" if match else "#fff3cd"
            badge_c  = "#0a3622" if match else "#856404"
            badge_tx = "✓ Match!" if match else f"→ {detected.capitalize()}"
            with cols[i % 3]:
                st.markdown(f"""
                <div style="background:{meta['bg']};border-radius:14px;
                            padding:16px;text-align:center;margin-bottom:12px">
                    <div style="font-size:3rem">{chosen}</div>
                    <div style="font-weight:700;color:{meta['color']};margin:6px 0 4px">
                        {meta['icon']} {mood.capitalize()}
                    </div>
                    <div style="font-size:0.78rem;color:#666">Your pick for this mood</div>
                    <div style="margin-top:8px">
                        <span style="background:{badge_bg};color:{badge_c};
                                     padding:3px 12px;border-radius:20px;
                                     font-size:0.8rem;font-weight:600">
                            {badge_tx}
                        </span>
                    </div>
                    <div style="font-size:0.75rem;color:#999;margin-top:6px">
                        model confidence {verdict['confidence']:.0f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()

        # Personality summary based on picks
        match_count = sum(
            1 for mood, chosen in votes.items()
            if predict(chosen, artifacts)["predicted_mood"] == mood
        )
        pct = match_count / total_rounds * 100

        if pct >= 80:
            summary = ("🎯 Emoji Genius", "Your emoji intuition is razor sharp — the model agrees with almost all your picks!", "#d1e7dd", "#0a3622")
        elif pct >= 50:
            summary = ("🤔 Mixed Signals", "You and the model partially agree — your emoji language is unique!", "#fff3cd", "#856404")
        else:
            summary = ("🌀 Emoji Rebel", "Your emoji choices defy the model — you've got a very personal emoji style!", "#f8d7da", "#842029")

        title, desc, bg, fg = summary
        st.markdown(f"""
        <div style="background:{bg};border-radius:14px;padding:20px 24px;text-align:center">
            <div style="font-size:1.4rem;font-weight:700;color:{fg}">{title}</div>
            <div style="color:{fg};margin-top:6px;font-size:0.95rem">{desc}</div>
            <div style="margin-top:8px;color:{fg};font-size:0.85rem">
                {match_count}/{total_rounds} emoji choices matched the AI's expectation
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄  Play again", use_container_width=True, type="primary"):
            st.session_state.battle_round  = 0
            st.session_state.battle_votes  = {}
            st.session_state.battle_done   = False
            st.session_state.battle_picked = None
            st.session_state.battle_result = None
            st.rerun()

    # ── Active battle round ───────────────────────────────
    else:
        round_data = BATTLE_ROUNDS[cur_round]
        mood       = round_data["mood"]
        meta       = MOOD_META.get(mood, {"color":"#888","bg":"#eee","icon":"?"})

        # Progress bar
        progress_pct = cur_round / total_rounds
        st.markdown(f"""
        <div style="margin-bottom:6px;display:flex;justify-content:space-between;
                    font-size:0.82rem;color:#888">
            <span>Round {cur_round+1} of {total_rounds}</span>
            <span>{int(progress_pct*100)}% complete</span>
        </div>
        <div style="background:#e9ecef;border-radius:10px;height:8px;margin-bottom:1.5rem">
            <div style="background:{meta['color']};width:{int(progress_pct*100)}%;
                        height:8px;border-radius:10px;transition:width 0.3s"></div>
        </div>
        """, unsafe_allow_html=True)

        # Question card
        st.markdown(f"""
        <div style="background:{meta['bg']};border-left:5px solid {meta['color']};
                    border-radius:14px;padding:20px 24px;margin-bottom:1.5rem;text-align:center">
            <div style="font-size:2.2rem">{meta['icon']}</div>
            <div style="font-size:1.35rem;font-weight:700;color:{meta['color']};margin-top:8px">
                {round_data['question']}
            </div>
            <div style="color:#888;font-size:0.85rem;margin-top:4px">
                Tap the emoji you think fits best — then see what the AI thinks
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Emoji option buttons
        options = round_data["options"]
        picked  = st.session_state.battle_picked

        btn_cols = st.columns(len(options))
        for i, emoji_opt in enumerate(options):
            with btn_cols[i]:
                is_picked = picked == emoji_opt
                border    = f"3px solid {meta['color']}" if is_picked else "2px solid #dee2e6"
                bg_c      = meta["bg"] if is_picked else "#fff"
                st.markdown(f"""
                <div style="text-align:center;padding:16px 8px;background:{bg_c};
                            border:{border};border-radius:14px;cursor:pointer;
                            margin-bottom:4px;transition:all 0.2s">
                    <div style="font-size:2.8rem">{emoji_opt}</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Pick", key=f"pick_{cur_round}_{i}",
                             use_container_width=True):
                    st.session_state.battle_picked = emoji_opt
                    st.rerun()

        # After pick — show AI verdict before moving on
        if picked:
            verdict  = predict(picked, artifacts)
            detected = verdict["predicted_mood"]
            conf     = verdict["confidence"]
            match    = detected == mood

            if match:
                msg    = f"✅ The AI agrees! It also reads **{picked}** as **{mood}** ({conf:.0f}% confident)"
                vbg    = "#d1e7dd"; vfg = "#0a3622"
            else:
                msg    = f"🤔 Interesting! The AI reads **{picked}** as **{detected}** ({conf:.0f}%), not {mood}"
                vbg    = "#fff3cd"; vfg = "#856404"

            st.markdown(f"""
            <div style="background:{vbg};border-radius:12px;padding:14px 18px;
                        margin-top:1rem;color:{vfg};font-size:0.95rem">
                {msg}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            next_label = "Next round ➜" if cur_round < total_rounds - 1 else "See my results 🏆"
            if st.button(next_label, type="primary", use_container_width=True):
                st.session_state.battle_votes[mood] = picked
                st.session_state.battle_picked      = None
                if cur_round + 1 >= total_rounds:
                    st.session_state.battle_done = True
                else:
                    st.session_state.battle_round += 1
                st.rerun()


# ════════════════════════════════════════════════════════
# TAB 4 — Batch Analyzer
# ════════════════════════════════════════════════════════
with tab_batch:
    st.markdown("**Upload a CSV → get mood + sarcasm for every row → download results**")

    col_u, col_c = st.columns([3,1])
    with col_u:
        uploaded = st.file_uploader("Drop your CSV here", type=["csv"], label_visibility="collapsed")
    with col_c:
        text_col = st.text_input("Text column", "text")
        max_rows = st.slider("Max rows", 10, 500, 100)

    if not uploaded:
        st.markdown("""
        <div style="background:#f8f9fa;border-radius:12px;padding:20px 24px;
                    border:2px dashed #dee2e6;text-align:center;color:#888">
            <div style="font-size:2rem">📂</div>
            <div>Upload a CSV with a text column</div>
            <div style="font-size:0.8rem;margin-top:6px">
                Expected format: a column named <code>text</code> (or change the name above)
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        try:
            raw_df = pd.read_csv(uploaded).head(max_rows)
        except Exception as e:
            st.error(f"Could not read file: {e}")
            raw_df = None

        if raw_df is not None:
            if text_col not in raw_df.columns:
                st.error(f"Column '{text_col}' not found. Columns available: {list(raw_df.columns)}")
            else:
                prog = st.progress(0, text="Analyzing...")
                out  = []
                for idx,(_, row) in enumerate(raw_df.iterrows()):
                    txt = str(row[text_col])
                    r   = predict(txt, artifacts)
                    s   = detect_sarcasm(txt, sarcasm_model)
                    out.append({
                        "text":       txt[:70],
                        "mood":       r["predicted_mood"],
                        "confidence": f"{r['confidence']:.0f}%",
                        "sarcasm":    "Yes" if s["is_sarcastic"] else "No",
                        "sarc_%":     f"{s['confidence']:.0f}%",
                        "emojis":     r["emoji_features"]["emoji_count"],
                    })
                    prog.progress((idx+1)/len(raw_df),
                                  text=f"Analyzed {idx+1}/{len(raw_df)} rows...")
                prog.empty()

                out_df = pd.DataFrame(out)
                mood_c = Counter(out_df["mood"])
                sarc_n = (out_df["sarcasm"]=="Yes").sum()

                # Summary metrics
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Rows analyzed",    len(out_df))
                c2.metric("Dominant mood",    mood_c.most_common(1)[0][0].capitalize())
                c3.metric("Sarcasm found",    f"{sarc_n} rows")
                c4.metric("Avg emojis/row",   f"{out_df['emojis'].mean():.1f}")

                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    st.markdown("**Mood distribution**")
                    fig, ax = plt.subplots(figsize=(5,3))
                    mc   = out_df["mood"].value_counts()
                    clrs = [MOOD_META.get(m,{}).get("color","#aaa") for m in mc.index]
                    bars = ax.bar(mc.index, mc.values, color=clrs, width=0.55)
                    ax.bar_label(bars, padding=3, fontsize=9)
                    ax.spines[["top","right"]].set_visible(False)
                    ax.set_ylabel("Count")
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close()

                with col_v2:
                    st.markdown("**Sarcasm vs sincere**")
                    fig, ax = plt.subplots(figsize=(5,3))
                    sc = out_df["sarcasm"].value_counts()
                    ax.pie(sc.values, labels=sc.index,
                           colors=["#fff3cd","#d1e7dd"],
                           autopct="%1.0f%%", startangle=90,
                           wedgeprops={"width":0.55}, textprops={"fontsize":10})
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close()

                st.dataframe(out_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇ Download results CSV",
                    out_df.to_csv(index=False).encode("utf-8"),
                    "mood_results.csv", "text/csv",
                    use_container_width=True,
                    type="primary",
                )
