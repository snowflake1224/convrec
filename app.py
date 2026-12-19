"""
convrec Streamlit demo — load-only poetry artifacts, real memory + rankings.

Launch (from this directory):
  export CONVREC_ARTIFACTS_DIR="$(pwd)/artifacts/poetry"
  streamlit run app.py

Never downloads, rebuilds or retrains.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from streamlit_app.demo_service import (
    SCENARIO,
    ArtifactError,
    DemoService,
    DemoState,
    default_artifacts_dir,
)
from streamlit_app import diagnostics as D
from streamlit_app import snapshots as S


st.set_page_config(
    page_title="convrec — dual memory demo",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- style
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1200px; }
      h1 { font-weight: 650; letter-spacing: -0.02em; }
      .rec-card {
        background: #f7f8fa; border: 1px solid #e6e8ee; border-radius: 10px;
        padding: 0.85rem 1rem; margin-bottom: 0.55rem;
      }
      .rec-card .title { font-weight: 600; color: #1a1d26; font-size: 1.02rem; }
      .rec-card .meta { color: #5b6170; font-size: 0.9rem; margin-top: 0.15rem; }
      .rec-card .tags { color: #3d6b8f; font-size: 0.82rem; margin-top: 0.35rem; }
      .badge {
        display: inline-block; background: #eef3f8; color: #2c4a66;
        border-radius: 6px; padding: 0.1rem 0.45rem; font-size: 0.75rem; margin-right: 0.25rem;
      }
      .badge.warn { background: #fce8e6; color: #8a2c1e; }
      .badge.ok { background: #e6f4ea; color: #1e6b3a; }
      .muted { color: #6b7280; font-size: 0.9rem; }
      div[data-testid="stSidebar"] { background: #fafbfc; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading poetry artifacts (no training)…")
def get_service(artifacts_dir: str) -> DemoService:
    return DemoService(artifacts_dir=artifacts_dir, adaptive_questions=False, k=5)


def _init_state(artifacts_dir: str):
    if "demo" not in st.session_state:
        st.session_state.demo = DemoState(artifacts_dir=artifacts_dir, ready=True)


def _next_turn_id(state: DemoState) -> int:
    state.last_turn_id += 1
    return state.last_turn_id


def _apply_turn(state: DemoState, snap: S.TurnSnapshot, turn_id: int):
    if snap.note == "skipped_duplicate_turn":
        return
    state.turns.append(snap.to_dict())
    state.chat_log.append({"role": "user", "text": snap.utterance, "turn_id": turn_id})
    lines = []
    if snap.contradiction:
        lines.append("Contradiction detected — preference routed to session memory (M^S).")
    for e in snap.events:
        kind = e.get("kind") if isinstance(e, dict) else getattr(e, "kind", "")
        if kind in ("reversal", "pivot", "promoted"):
            lines.append(D.format_event(e))
    if snap.question:
        lines.append(f"Bot asks: {snap.question}")
    state.chat_log.append({
        "role": "assistant",
        "text": "\n".join(lines) if lines else "Recommendations updated.",
        "recs": snap.recs,
        "turn_id": turn_id,
    })
    if snap.session_label.startswith("Session 1") and not state.session1_recs:
        state.session1_recs = list(snap.recs)
        state.session1_memory = dict(snap.memory_after)
    if snap.contradiction:
        state.contradiction_turn_id = turn_id


def render_book_cards(recs: list[dict], key_prefix: str = ""):
    if not recs:
        st.caption("No recommendations.")
        return
    for i, r in enumerate(recs, 1):
        tags = r.get("tags") or r.get("why") or []
        tag_html = " ".join(f'<span class="badge">{t}</span>' for t in tags[:6])
        score = r.get("score")
        score_s = f"{score:.3f}" if isinstance(score, (int, float)) else "—"
        st.markdown(
            f"""
            <div class="rec-card">
              <div class="title">{i}. {r.get('title') or '—'}</div>
              <div class="meta">{r.get('author') or 'Unknown author'} · score {score_s}</div>
              <div class="tags">{tag_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_memory_panel(mem: dict, title: str = "Memory"):
    st.markdown(f"**{title}**")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Long-term M^L")
        rows = D.memory_rows(mem, "L", 12)
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            st.caption("empty")
    with c2:
        st.caption("Effective prefs (ranking)")
        rows = D.memory_rows(mem, "effective", 12)
        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
        else:
            st.caption("empty")
    s_rows = D.memory_rows(mem, "S", 12)
    st.caption("Session buffer M^S")
    if s_rows:
        st.dataframe(s_rows, hide_index=True, use_container_width=True)
    else:
        st.caption("empty")


def main():
    st.title("convrec")
    st.markdown(
        '<p class="muted">Conversational book recommender — dual memory, contradiction routing, '
        "real LambdaRank scores. Poetry subset · load-only artifacts.</p>",
        unsafe_allow_html=True,
    )

    default_dir = str(default_artifacts_dir())
    with st.sidebar:
        st.subheader("Artifacts")
        artifacts_dir = st.text_input(
            "ARTIFACTS_DIR",
            value=st.session_state.get("artifacts_dir_input", default_dir),
            help="Precomputed poetry build. No download / rebuild / retrain on launch.",
            key="artifacts_dir_input",
        )
        st.caption("Env override: CONVREC_ARTIFACTS_DIR")

        try:
            svc = get_service(artifacts_dir)
            stats = svc.catalog_stats()
            st.success(f"Loaded · {stats['works']:,} works · τ={stats['tau_eff']}")
            st.caption(stats["artifacts_dir"])
        except ArtifactError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Failed to load artifacts: {type(e).__name__}: {e}")
            st.stop()

        _init_state(artifacts_dir)
        state: DemoState = st.session_state.demo

        st.divider()
        st.subheader("Session")
        n_sess = svc.sess.memory.n_sessions if svc.sess is not None else (
            svc.store.load(svc.demo_user).n_sessions if svc.memory_path().exists() else 0
        )
        st.write(f"Current session count on disk: **{n_sess}**")
        b1, b2, b3 = st.columns(3)
        if b1.button("Session 1", use_container_width=True, help="Fresh demo user, open session 1 (no utterance yet)"):
            svc.reset_demo()
            st.session_state.demo = DemoState(artifacts_dir=artifacts_dir, ready=True, scenario_step=-1)
            st.rerun()
        if b2.button("New Session", use_container_width=True, help="End current session (persist M^L) and open the next"):
            svc.new_session()
            st.rerun()
        if b3.button("Reset Demo", use_container_width=True, type="primary",
                     help="Delete only the streamlit-demo memory file"):
            svc.reset_demo()
            st.session_state.demo = DemoState(artifacts_dir=artifacts_dir, ready=True)
            st.rerun()

        st.divider()
        st.subheader("Scripted Loom demo")
        st.caption("Verified RuleExtractor utterances (classics → beat).")
        for i, step in enumerate(SCENARIO):
            label = f"Run {step['label'].split('—')[0].strip()}"
            disabled = state.scenario_step + 1 != i and not (i == 0 and state.scenario_step == -1)
            # Allow running in order only
            can_run = (state.scenario_step == i - 1)
            if st.button(label, key=f"sc_{i}", use_container_width=True, disabled=not can_run):
                tid = _next_turn_id(state)
                prev = SCENARIO[state.scenario_step]["session"] if state.scenario_step >= 0 else None
                if i == 0:
                    svc.reset_demo()
                    st.session_state.demo = DemoState(artifacts_dir=artifacts_dir, ready=True)
                    state = st.session_state.demo
                    tid = _next_turn_id(state)
                    prev = None
                snap = svc.run_scenario_step(i, previous_session=prev, turn_id=tid,
                                             applied=state.applied_turn_ids)
                _apply_turn(state, snap, tid)
                state.scenario_step = i
                if i == 0:
                    state.session1_recs = list(snap.recs)
                    state.session1_memory = dict(snap.memory_after)
                st.rerun()

        if st.button("Run full 3-session scenario", use_container_width=True, type="secondary"):
            svc.reset_demo()
            st.session_state.demo = DemoState(artifacts_dir=artifacts_dir, ready=True)
            state = st.session_state.demo
            prev = None
            for i, step in enumerate(SCENARIO):
                tid = _next_turn_id(state)
                snap = svc.run_scenario_step(i, previous_session=prev, turn_id=tid,
                                             applied=state.applied_turn_ids)
                _apply_turn(state, snap, tid)
                state.scenario_step = i
                if i == 0:
                    state.session1_recs = list(snap.recs)
                    state.session1_memory = dict(snap.memory_after)
                prev = step["session"]
            st.rerun()

        with st.expander("Locked utterances"):
            for step in SCENARIO:
                st.code(step["utterance"], language=None)

    # ------------------------------------------------------------------ main columns
    state = st.session_state.demo
    left, right = st.columns([1.15, 1.0], gap="large")

    with left:
        st.subheader("Chat")
        if not state.chat_log:
            st.info("Run **Session 1** from the sidebar (or the full scenario) to start the Loom path.")
        for msg in state.chat_log:
            with st.chat_message(msg["role"]):
                st.markdown(msg.get("text") or "")
                if msg.get("recs"):
                    render_book_cards(msg["recs"])

        free = st.chat_input("Or type a free-form request (RuleExtractor)…")
        if free:
            svc.ensure_session()
            tid = _next_turn_id(state)
            snap = svc.respond(free.strip(), session_label="free-form", turn_id=tid,
                               applied=state.applied_turn_ids)
            _apply_turn(state, snap, tid)
            st.rerun()

    with right:
        st.subheader("Live memory")
        mem_now = None
        if state.turns:
            mem_now = state.turns[-1]["memory_after"]
        elif svc.sess is not None:
            mem_now = S.snapshot_memory(svc.sess.memory)
        elif svc.memory_path().exists():
            mem_now = S.snapshot_memory(svc.store.load(svc.demo_user))
        if mem_now:
            render_memory_panel(mem_now, "Current")
            if any(e.get("kind") in ("reversal", "pivot") for t in state.turns for e in t.get("events", [])):
                st.markdown('<span class="badge warn">contradiction seen this demo</span>',
                            unsafe_allow_html=True)
        else:
            st.caption("Memory appears after the first turn.")

        st.divider()
        st.subheader("Before / after contradiction")
        contra = next((t for t in reversed(state.turns) if t.get("contradiction")), None)
        if contra and state.session1_recs:
            st.caption("Recommendations: Session 1 vs Session 2 (real model outputs)")
            cmp = S.compare_recs(state.session1_recs, contra["recs"])
            rows = []
            for r in cmp["rows"]:
                rows.append({
                    "rank": r["rank"],
                    "before": r["before_title"],
                    "before_why": ", ".join(r["before_why"] or []),
                    "after": r["after_title"],
                    "after_why": ", ".join(r["after_why"] or []),
                    "after_score": r["after_score"],
                })
            st.dataframe(rows, hide_index=True, use_container_width=True)

            st.caption("Memory: immediately before vs after the contradiction turn")
            diff = S.compare_memory(contra["memory_before"], contra["memory_after"])
            if diff["changed"]:
                st.dataframe(diff["changed"], hide_index=True, use_container_width=True)
            for line in diff.get("explanation_after") or []:
                st.markdown(f'<span class="badge warn">{line}</span>', unsafe_allow_html=True)
        else:
            st.caption("Run Session 1 then Session 2 to unlock the comparison.")

        st.divider()
        st.subheader("Technical trace")
        if state.turns:
            last = state.turns[-1]
            with st.expander("Latest turn", expanded=True):
                for step in D.build_trace(last):
                    st.markdown(f"**{step['step']}**")
                    for line in step.get("detail") or []:
                        st.text(line)
            if len(state.turns) > 1:
                with st.expander("Earlier turns"):
                    for t in state.turns[:-1]:
                        st.markdown(f"*{t.get('session_label')}* — {t.get('utterance')}")
                        for step in D.build_trace(t):
                            st.markdown(f"**{step['step']}**")
                            for line in step.get("detail") or []:
                                st.text(line)
        else:
            st.caption("Trace fills in from real extraction → events → ranking fields.")


if __name__ == "__main__":
    main()
