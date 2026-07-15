from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except Exception:  # pragma: no cover - Streamlit version compatibility.
    def get_script_run_ctx():  # type: ignore[no-redef]
        return None

from multi_agent_ai.model_pool import PersistentCheckpointPool, register_session_pool
from multi_agent_ai.orchestrator import ExhibitOrchestrator
from multi_agent_ai.schemas import GuardedProgramResult, PolicyRunResult, SceneValidationResult, TaskSelection


st.set_page_config(
    page_title="UR5 VLA Exhibit Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        --bg: #080b10;
        --panel: #101720;
        --panel-2: #141d28;
        --line: #263443;
        --line-2: #334457;
        --text: #e8eef5;
        --muted: #8fa0b3;
        --blue: #3b82f6;
        --cyan: #22d3ee;
        --green: #22c55e;
        --amber: #f59e0b;
        --red: #ef4444;
    }
    .stApp {
        background: var(--bg);
        color: var(--text);
    }
    .block-container {
        padding: 1.15rem 1.7rem 2.2rem;
        max-width: 1500px;
    }
    [data-testid="stSidebar"] {
        background: #0d131b;
        border-right: 1px solid var(--line);
    }
    .console-header {
        border: 1px solid var(--line);
        background: #101720;
        border-radius: 8px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .console-title {
        font-size: 1.72rem;
        line-height: 1.15;
        font-weight: 760;
        letter-spacing: 0;
    }
    .console-subtitle {
        color: var(--muted);
        margin-top: 6px;
        font-size: 0.96rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 13px;
    }
    .badge {
        border: 1px solid var(--line-2);
        border-radius: 999px;
        padding: 5px 10px;
        color: #d8e3ee;
        background: #0c1219;
        font-size: 0.82rem;
        font-weight: 650;
    }
    .badge-blue { border-color: #2563eb; color: #bfdbfe; }
    .badge-green { border-color: #15803d; color: #bbf7d0; }
    .badge-amber { border-color: #b45309; color: #fde68a; }
    .badge-red { border-color: #b91c1c; color: #fecaca; }
    .panel {
        border: 1px solid var(--line);
        background: var(--panel);
        border-radius: 8px;
        padding: 16px 18px;
        min-height: 100px;
    }
    .panel h3 {
        margin: 0 0 12px;
        font-size: 1.03rem;
        font-weight: 720;
    }
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin: 12px 0 16px;
    }
    .metric {
        border: 1px solid var(--line);
        background: var(--panel-2);
        border-radius: 8px;
        padding: 12px 14px;
        min-height: 76px;
    }
    .metric-label {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 690;
        text-transform: uppercase;
    }
    .metric-value {
        margin-top: 6px;
        font-size: 0.98rem;
        font-weight: 730;
        overflow-wrap: anywhere;
    }
    .steps {
        display: grid;
        gap: 8px;
    }
    .step {
        display: grid;
        grid-template-columns: 92px 1fr;
        gap: 10px;
        align-items: start;
        border: 1px solid var(--line);
        background: #0c1219;
        border-radius: 8px;
        padding: 10px 12px;
    }
    .step-state {
        border-radius: 999px;
        padding: 4px 8px;
        text-align: center;
        font-size: 0.72rem;
        font-weight: 760;
        letter-spacing: 0;
        border: 1px solid var(--line-2);
        color: var(--muted);
    }
    .state-running { color: #bfdbfe; border-color: #2563eb; }
    .state-pass { color: #bbf7d0; border-color: #15803d; }
    .state-blocked { color: #fecaca; border-color: #b91c1c; }
    .state-skip { color: #fde68a; border-color: #b45309; }
    .step-title {
        font-weight: 720;
        color: var(--text);
    }
    .step-detail {
        color: var(--muted);
        font-size: 0.86rem;
        margin-top: 2px;
        overflow-wrap: anywhere;
    }
    .event-log {
        border: 1px solid var(--line);
        background: #070a0f;
        border-radius: 8px;
        padding: 11px 13px;
        height: 230px;
        overflow-y: auto;
        color: #c8d5e1;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.82rem;
        white-space: pre-wrap;
    }
    .stTextArea textarea, .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        background: #0a1017;
        color: var(--text);
        border-color: var(--line-2);
    }
    .stButton > button {
        border-radius: 6px;
        border: 1px solid #2563eb;
        background: #1d4ed8;
        color: #ffffff;
        font-weight: 720;
        min-height: 2.65rem;
    }
    .stButton > button:hover {
        border-color: #60a5fa;
        background: #2563eb;
        color: #ffffff;
    }
    .stButton > button:disabled {
        background: #151f2b;
        border-color: #263443;
        color: #778799;
    }
    div[data-testid="stExpander"] {
        border-color: var(--line);
        background: #0c1219;
        border-radius: 8px;
    }
</style>
""",
    unsafe_allow_html=True,
)


RUN_PROFILES: dict[str, dict[str, Any]] = {
    "Real UR5 + Digital Twin": {
        "runtime_mode": "real",
        "layout_source": "real",
        "seed_enabled": False,
        "default_seed": None,
        "real_motion_capable": True,
        "summary": "Real table camera, LIBERO rollout, .prog export, guarded UR5 handoff.",
    },
    "Gazebo + Digital Twin": {
        "runtime_mode": "gazebo",
        "layout_source": "real",
        "seed_enabled": False,
        "default_seed": None,
        "real_motion_capable": False,
        "summary": "Real camera placement, Gazebo execution, videos, .prog export.",
    },
    "Gazebo + Seed": {
        "runtime_mode": "gazebo",
        "layout_source": "seed",
        "seed_enabled": True,
        "default_seed": 2586,
        "real_motion_capable": False,
        "summary": "Seeded placement, Gazebo execution, videos, .prog export.",
    },
    "LIBERO Sim + Digital Twin": {
        "runtime_mode": "sim",
        "layout_source": "real",
        "seed_enabled": False,
        "default_seed": None,
        "real_motion_capable": False,
        "summary": "Real camera placement in LIBERO only; no Gazebo launch.",
    },
    "LIBERO Sim + Seed": {
        "runtime_mode": "sim",
        "layout_source": "seed",
        "seed_enabled": True,
        "default_seed": 2586,
        "real_motion_capable": False,
        "summary": "Seeded LIBERO-only rollout, video, .prog export.",
    },
}

STEP_ORDER = [
    "Host grounding",
    "Scene validation",
    "Policy rollout",
    "Guarded grasp",
    "Vision adjustment",
    "Real execution",
]


def _orchestrator() -> ExhibitOrchestrator:
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = ExhibitOrchestrator()
    return st.session_state.orchestrator


def _streamlit_session_id() -> str | None:
    try:
        ctx = get_script_run_ctx()
        return str(getattr(ctx, "session_id", "") or "") or None
    except Exception:
        return None


def _model_pool(session_id: str | None) -> PersistentCheckpointPool:
    pool = st.session_state.get("model_pool")
    if (
        not isinstance(pool, PersistentCheckpointPool)
        or not hasattr(pool, "preload_all")
        or getattr(pool, "POOL_VERSION", None) != PersistentCheckpointPool.POOL_VERSION
    ):
        if pool is not None and hasattr(pool, "stop_all"):
            try:
                pool.stop_all()
            except Exception:
                pass
        st.session_state.model_pool = PersistentCheckpointPool()
    pool = st.session_state.model_pool
    stopped_sessions = register_session_pool(session_id, pool)
    if stopped_sessions:
        st.session_state.setdefault("events", []).append(
            f"[{time.strftime('%H:%M:%S')}] model_pool: browser session changed; unloaded stale GPU checkpoint processes."
        )
    return pool


def _init_state() -> None:
    st.session_state.setdefault("selection", None)
    st.session_state.setdefault("scene", None)
    st.session_state.setdefault("policy", None)
    st.session_state.setdefault("guarded", None)
    st.session_state.setdefault("steps", {name: {"state": "pending", "detail": ""} for name in STEP_ORDER})
    st.session_state.setdefault("events", [])
    st.session_state.setdefault("overall_status", "Idle")


def _reset_run() -> None:
    st.session_state.selection = None
    st.session_state.scene = None
    st.session_state.policy = None
    st.session_state.guarded = None
    st.session_state.steps = {name: {"state": "pending", "detail": ""} for name in STEP_ORDER}
    st.session_state.events = []
    st.session_state.overall_status = "Idle"


def _event(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    st.session_state.events.append(f"[{stamp}] {message}")


def _step(name: str, state: str, detail: str = "") -> None:
    st.session_state.steps[name] = {"state": state, "detail": detail}
    if detail:
        _event(f"{name}: {detail}")
    else:
        _event(f"{name}: {state}")


def _state_html(state: str) -> str:
    cls = {
        "running": "state-running",
        "pass": "state-pass",
        "blocked": "state-blocked",
        "skip": "state-skip",
    }.get(state, "")
    label = {
        "pending": "PENDING",
        "running": "RUNNING",
        "pass": "PASS",
        "blocked": "BLOCKED",
        "skip": "SKIP",
    }.get(state, state.upper())
    return f'<div class="step-state {cls}">{label}</div>'


def _render_steps() -> None:
    rows = []
    for name in STEP_ORDER:
        item = st.session_state.steps.get(name, {"state": "pending", "detail": ""})
        rows.append(
            '<div class="step">'
            f'{_state_html(item["state"])}'
            "<div>"
            f'<div class="step-title">{name}</div>'
            f'<div class="step-detail">{item.get("detail", "")}</div>'
            "</div>"
            "</div>"
        )
    st.markdown('<div class="steps">' + "".join(rows) + "</div>", unsafe_allow_html=True)


def _profile_badges(profile_name: str, profile: dict[str, Any], scene_required: bool, dry_run: bool) -> str:
    badges = [
        f'<span class="badge badge-blue">Profile: {profile_name}</span>',
        f'<span class="badge">Runtime: {profile["runtime_mode"].upper()}</span>',
        f'<span class="badge">Layout: {"DIGITAL TWIN" if profile["layout_source"] == "real" else "SEED"}</span>',
    ]
    badges.append(
        '<span class="badge badge-green">Scene gate: ON</span>'
        if scene_required
        else '<span class="badge badge-amber">Scene gate: OFF</span>'
    )
    if dry_run:
        badges.append('<span class="badge badge-amber">Dry run</span>')
    return '<div class="badge-row">' + "".join(badges) + "</div>"


def _metric(label: str, value: str) -> str:
    return (
        '<div class="metric">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        "</div>"
    )


def _show_json(label: str, data: Any) -> None:
    with st.expander(label, expanded=False):
        if hasattr(data, "to_dict"):
            data = data.to_dict()
        st.code(json.dumps(data, indent=2), language="json")


def _pool_status_rows(pool: PersistentCheckpointPool) -> str:
    rows = pool.status()
    if not rows:
        return "No checkpoint preload process is running."
    lines = []
    for row in rows:
        if not row["alive"]:
            state = "EXITED"
        elif row["running"]:
            state = "RUNNING"
        elif row["ready"]:
            state = "READY"
        else:
            state = "LOADING"
        detail = row.get("last_error") or row.get("recent_log") or ""
        pid = row.get("pid") or "-"
        wait_flag = "wait1=yes" if row.get("wait_before_first_supported") else "wait1=no"
        lines.append(f"task {row['task_id']}: {state} | pid={pid} | {wait_flag} | episodes={row['completed_count']} | {detail}")
    return "\n".join(lines)


def _short_path(path: str | None) -> str:
    if not path:
        return "-"
    text = str(path)
    if text.startswith("/workspace/"):
        return text
    try:
        rel = Path(text).resolve().relative_to(Path.cwd().resolve())
        return str(rel)
    except Exception:
        return text


def _run_grounding(orch: ExhibitOrchestrator, visitor_text: str) -> TaskSelection:
    _step("Host grounding", "running", "Classifying visitor input.")
    selection = orch.classify(visitor_text)
    st.session_state.selection = selection
    if selection.intent == "robot_task":
        _step("Host grounding", "pass", f"Task {selection.task_id}: {selection.canonical_prompt}")
    elif selection.intent == "question":
        _step("Host grounding", "pass", "Answered as a project question.")
    else:
        _step("Host grounding", "blocked", selection.reason)
    return selection


def _run_pipeline(
    orch: ExhibitOrchestrator,
    *,
    visitor_text: str,
    profile: dict[str, Any],
    device: str,
    dry_run: bool,
    seed_value: int | None,
    use_model_pool: bool,
    model_pool: PersistentCheckpointPool,
    allow_real_execution: bool,
    execute_postgrasp: bool,
    correction_x_mm: float,
    correction_y_mm: float,
    status_slot,
) -> None:
    def render_stage_status() -> None:
        status_slot.empty()
        with status_slot.container():
            _render_steps()

    _reset_run()
    st.session_state.overall_status = "Running"
    render_stage_status()

    selection = _run_grounding(orch, visitor_text)
    render_stage_status()
    if selection.intent != "robot_task":
        st.session_state.overall_status = "Ready" if selection.intent == "question" else "Blocked"
        return

    runtime_mode = str(profile["runtime_mode"])
    layout_source = str(profile["layout_source"])
    scene_required = orch.scene_validation_required(runtime_mode, layout_source=layout_source)
    seed = int(seed_value) if layout_source == "seed" and seed_value is not None else None

    if scene_required and dry_run:
        _step("Scene validation", "skip", "Dry run selected; camera validation skipped.")
    elif scene_required:
        _step("Scene validation", "running", "Checking ArUco markers, objects, bounds, and stability.")
        render_stage_status()
        scene = orch.validate_scene(selection)
        st.session_state.scene = scene
        if scene.ok:
            _step("Scene validation", "pass", "Scene is valid for policy execution.")
        else:
            _step("Scene validation", "blocked", "; ".join(scene.messages[:2]))
            st.session_state.overall_status = "Blocked"
            render_stage_status()
            return
    else:
        _step("Scene validation", "skip", "Seeded placement selected; real camera gate skipped.")

    _step("Policy rollout", "running", "Running policy, recording video, saving action trace, exporting .prog.")
    render_stage_status()

    last_log_update = {"t": 0.0}

    def on_policy_log(line: str) -> None:
        line = line.strip()
        if not line:
            return
        _event(f"runner: {line}")
        now = time.time()
        if now - last_log_update["t"] > 0.75:
            last_log_update["t"] = now
            detail = line[-220:]
            st.session_state.steps["Policy rollout"] = {"state": "running", "detail": detail}
            render_stage_status()

    try:
        if use_model_pool and not dry_run and PersistentCheckpointPool.supported_runtime(runtime_mode):
            _event("model_pool: ensuring task 0 and task 2 checkpoints are resident.")
            model_pool.start_all(
                runtime_mode=runtime_mode,
                layout_source=layout_source,
                seed=seed,
                device=device,
            )
            policy = model_pool.run_task(
                int(selection.task_id),
                runtime_mode=runtime_mode,
                layout_source=layout_source,
                seed=seed,
                device=device,
                progress_callback=on_policy_log,
            )
        else:
            policy = orch.run_policy(
                selection,
                dry_run=dry_run,
                device=device,
                runtime_mode=runtime_mode,
                layout_source=layout_source,
                seed=seed,
                episode_count=1,
                progress_callback=on_policy_log,
            )
    except Exception as exc:
        _step("Policy rollout", "blocked", str(exc))
        st.session_state.overall_status = "Blocked"
        render_stage_status()
        return
    st.session_state.policy = policy
    if policy.status == "pass":
        detail = f"Program: {_short_path(policy.program_path)}"
        if policy.video_path:
            detail += f" | Video: {_short_path(policy.video_path)}"
        _step("Policy rollout", "pass", detail)
    elif dry_run:
        _step("Policy rollout", "skip", "Dry run produced the exact command only.")
        st.session_state.overall_status = "Dry run ready"
        render_stage_status()
        return
    else:
        _step("Policy rollout", "blocked", policy.message)
        st.session_state.overall_status = "Blocked"
        render_stage_status()
        return

    _step("Guarded grasp", "running", "Writing guarded manual handoff .prog files into the ROS program directory.")
    render_stage_status()
    guarded = orch.prepare_guarded_grasp(
        policy,
        correction_x_mm=correction_x_mm,
        correction_y_mm=correction_y_mm,
    )
    st.session_state.guarded = guarded
    if guarded.status == "pass":
        _step("Guarded grasp", "pass", f"Generated guarded segment: {_short_path(guarded.guarded_grasp_program)}")
    else:
        _step("Guarded grasp", "blocked", guarded.message)
        st.session_state.overall_status = "Blocked"
        render_stage_status()
        return

    _step(
        "Vision adjustment",
        "skip",
        "Armed for safe-height capture. Run the autonomous assist after the robot reaches the pregrasp safe height.",
    )

    _step(
        "Real execution",
        "skip",
        "Real execution is armed. Start launch_all.sh, then run scripts/run_autonomous_grasp_assist.sh --confirm-real.",
    )
    st.session_state.overall_status = "Ready for autonomous grasp assist"
    render_stage_status()


_init_state()
orch = _orchestrator()
pool = _model_pool(_streamlit_session_id())

default_mode = os.environ.get("AGENTIC_RUNTIME_MODE", "real").strip().lower()
default_profile = {
    "real": "Real UR5 + Digital Twin",
    "gazebo": "Gazebo + Seed",
    "sim": "LIBERO Sim + Seed",
}.get(default_mode, "Real UR5 + Digital Twin")

with st.sidebar:
    st.subheader("Run Profile")
    profile_name = st.selectbox(
        "Profile",
        list(RUN_PROFILES.keys()),
        index=list(RUN_PROFILES.keys()).index(default_profile),
    )
    profile = RUN_PROFILES[profile_name]
    st.caption(profile["summary"])
    seed_value: int | None = None
    if profile["seed_enabled"]:
        seed_value = int(
            st.number_input(
                "Placement seed",
                min_value=0,
                max_value=999999,
                value=int(profile["default_seed"] or 0),
                step=1,
            )
        )

    st.divider()
    st.subheader("Execution")
    device = st.selectbox("Policy device", ["cuda", "cuda:0", "cpu"], index=0)
    dry_run = st.checkbox("Dry-run command only", value=False)
    pool_supported = PersistentCheckpointPool.supported_runtime(str(profile["runtime_mode"]))
    use_pool = st.checkbox(
        "Keep task 0 and task 2 checkpoints loaded",
        value=pool_supported,
        disabled=not pool_supported or dry_run,
        help=(
            "Starts two persistent runner processes so both exhibit checkpoints stay resident on GPU. "
            "Gazebo is excluded because it owns a separate ROS launch process."
        ),
    )
    if not pool_supported:
        st.caption("Preload is not used for Gazebo because Gazebo owns a separate ROS launch process.")

    p1, p2 = st.columns(2)
    with p1:
        if st.button("Preload Both", use_container_width=True, disabled=not pool_supported or dry_run):
            _event("model_pool: preload requested for task 0 and task 2.")
            try:
                with st.spinner("Loading both checkpoints onto the selected device..."):
                    pool.preload_all(
                        runtime_mode=str(profile["runtime_mode"]),
                        layout_source=str(profile["layout_source"]),
                        seed=seed_value if profile["layout_source"] == "seed" else None,
                        device=device,
                        timeout_sec=900.0,
                        progress_callback=lambda line: _event(f"model_pool: {line}"),
                    )
                _event("model_pool: task 0 and task 2 are ready.")
                st.success("Both checkpoints are loaded and ready.")
                time.sleep(0.8)
                st.rerun()
            except Exception as exc:
                _event(f"model_pool: preload failed: {exc}")
                st.error(f"Checkpoint preload failed: {exc}")
                st.code(_pool_status_rows(pool), language="text")
    with p2:
        if st.button("Unload", use_container_width=True):
            pool.stop_all()
            _event("model_pool: stopped all preload processes.")
            st.rerun()
    st.code(_pool_status_rows(pool), language="text")

    st.divider()
    st.subheader("UR5 Grasp Assist")
    st.caption("The agent writes guarded .prog files and arms a safe-height vision assist. Start launch_all.sh separately before real execution.")
    with st.expander("Legacy fixed offset fallback", expanded=False):
        st.caption("Optional fallback only. Autonomous safe-height camera correction is preferred.")
        corr_x = st.slider("Table +x / robot-right (mm)", -40.0, 40.0, 0.0, 1.0)
        corr_y = st.slider("Table +y / away from robot (mm)", -40.0, 40.0, 0.0, 1.0)

scene_required = orch.scene_validation_required(
    str(profile["runtime_mode"]),
    layout_source=str(profile["layout_source"]),
)

st.markdown(
    '<div class="console-header">'
    '<div class="console-title">UR5 VLA Exhibit Control Console</div>'
    '<div class="console-subtitle">Visitor dialogue, scene validation, policy rollout, program export, and guarded UR5 handoff.</div>'
    + _profile_badges(profile_name, profile, scene_required, dry_run)
    + "</div>",
    unsafe_allow_html=True,
)

selection: TaskSelection | None = st.session_state.selection
scene: SceneValidationResult | None = st.session_state.scene
policy: PolicyRunResult | None = st.session_state.policy
guarded: GuardedProgramResult | None = st.session_state.guarded

task_value = "-" if not selection or selection.task_id is None else f"Task {selection.task_id}"
layout_value = "Digital twin" if profile["layout_source"] == "real" else f"Seed {seed_value}"
program_value = _short_path(policy.program_path if policy else None)
status_value = st.session_state.overall_status
st.markdown(
    '<div class="metric-strip">'
    + _metric("Status", status_value)
    + _metric("Selected Task", task_value)
    + _metric("Placement", layout_value)
    + _metric("Latest Program", program_value)
    + "</div>",
    unsafe_allow_html=True,
)

left, right = st.columns([0.95, 1.05], gap="large")

with left:
    st.markdown('<div class="panel"><h3>Visitor Console</h3>', unsafe_allow_html=True)
    visitor_text = st.text_area(
        "Visitor request or project question",
        value=st.session_state.get("visitor_text", "Can you pick the red cube?"),
        height=118,
        key="visitor_text",
        label_visibility="visible",
    )
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("Ground Request", use_container_width=True):
            _reset_run()
            _run_grounding(orch, visitor_text)
            st.session_state.overall_status = "Ready"
            st.rerun()
    with b2:
        run_clicked = st.button("Run Exhibit Pipeline", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><h3>Grounded Result</h3>', unsafe_allow_html=True)
    selection = st.session_state.selection
    if selection is None:
        st.info("Awaiting visitor input.")
    elif selection.intent == "question":
        st.info(selection.answer or "No answer produced.")
    elif selection.intent == "robot_task":
        st.success(f"Task {selection.task_id}: {selection.canonical_prompt}")
        st.caption(f"Checkpoint: {_short_path(selection.checkpoint_path)}")
    else:
        st.error(selection.reason)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel"><h3>Run Status</h3>', unsafe_allow_html=True)
    status_slot = st.empty()
    with status_slot.container():
        _render_steps()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><h3>Event Log</h3>', unsafe_allow_html=True)
    log_text = "\n".join(st.session_state.events[-80:]) if st.session_state.events else "No events yet."
    st.markdown(f'<div class="event-log">{log_text}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

if run_clicked:
    _run_pipeline(
        orch,
        visitor_text=visitor_text,
        profile=profile,
        device=device,
        dry_run=dry_run,
        seed_value=seed_value,
        use_model_pool=use_pool,
        model_pool=pool,
        allow_real_execution=False,
        execute_postgrasp=False,
        correction_x_mm=float(corr_x),
        correction_y_mm=float(corr_y),
        status_slot=status_slot,
    )
    st.rerun()

st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
tabs = st.tabs(["Scene", "Rollout", "Guarded Execution", "Diagnostics"])

with tabs[0]:
    scene = st.session_state.scene
    if scene is None:
        st.info("No scene validation result for the current run.")
    else:
        if scene.ok:
            st.success("Scene validation passed.")
        else:
            st.error("Scene validation blocked execution.")
        for msg in scene.messages:
            st.write(msg)
        for warning in scene.warnings:
            st.warning(warning)
        if scene.overlay_path and Path(scene.overlay_path).exists():
            st.image(scene.overlay_path, caption="Latest validation overlay", use_container_width=True)
        _show_json("Scene validation JSON", scene)

with tabs[1]:
    policy = st.session_state.policy
    if policy is None:
        st.info("No rollout has been run yet.")
    else:
        if policy.status == "pass":
            st.success(policy.message)
        elif policy.status == "blocked":
            st.warning(policy.message)
        else:
            st.error(policy.message)
        if policy.video_path and Path(policy.video_path).exists():
            st.video(policy.video_path)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Runtime", policy.runtime_mode.upper())
        c2.metric("Layout", "DIGITAL TWIN" if policy.layout_source == "real" else "SEED")
        c3.metric("Reward", f"{policy.total_reward:.3f}")
        c4.metric("Verifier", policy.task_success_source or "-")
        if policy.task_verification:
            msg = str(policy.task_verification.get("message", "") or "").strip()
            if msg:
                st.caption(msg)
        st.write(f"Action trace: `{_short_path(policy.action_trace_path)}`")
        st.write(f"Program: `{_short_path(policy.program_path)}`")
        _show_json("Policy result JSON", policy)

with tabs[2]:
    guarded = st.session_state.guarded
    if guarded is None:
        st.info("No guarded program has been generated for the current run.")
    else:
        if guarded.status == "pass":
            st.success(guarded.message)
        else:
            st.warning(guarded.message)
        st.write(f"Manual program: `{_short_path(guarded.guarded_grasp_program)}`")
        st.write(f"Pregrasp: `{_short_path(guarded.pregrasp_program)}`")
        st.write(f"Guarded attempt: `{_short_path(guarded.metadata.get('guarded_attempt_program'))}`")
        st.write(f"Rejoin: `{_short_path(guarded.rejoin_program)}`")
        st.write(f"Retry reset: `{_short_path(guarded.retry_reset_program)}`")
        st.write(f"Postgrasp: `{_short_path(guarded.postgrasp_program)}`")
        if guarded.execution_log:
            st.code("\n".join(guarded.execution_log), language="text")
        _show_json("Guarded grasp JSON", guarded)

    if st.session_state.guarded:
        st.divider()
        st.subheader("Vision Servo")
        servo_meta = (st.session_state.guarded.metadata or {}).get("vision_servo", {}) or {}
        report = servo_meta.get("report") or {}
        if report:
            if report.get("ok"):
                dist_mm = float(report.get("distance_m", 0.0)) * 1000.0
                st.success(
                    f"Last camera correction: {dist_mm:+.1f} mm toward {report.get('source_cube', 'cube')} "
                    f"({report.get('base_dx_m', 0.0) * 1000:+.1f}, {report.get('base_dy_m', 0.0) * 1000:+.1f}) mm in base frame."
                )
            else:
                st.warning(report.get("message", "No vision correction recorded."))
        if servo_meta.get("smooth_rejoin_applied"):
            st.caption(
                f"Smooth rejoin armed with {servo_meta.get('smooth_rejoin_waypoint_count', 0)} waypoints."
            )
        if st.button("Capture Safe-Height Adjustment", use_container_width=True):
            with st.spinner("Capturing camera and gripper/TCP TF at the current safe-height pose..."):
                refreshed = orch.refresh_vision_servo(st.session_state.guarded)
            st.session_state.guarded = refreshed
            new_report = (refreshed.metadata or {}).get("vision_servo", {}).get("report") or {}
            if new_report.get("ok"):
                _event(
                    f"vision_servo refresh: {new_report.get('message', '')}"
                )
                st.success("Safe-height correction written to the guarded attempt.")
            else:
                _event(f"vision_servo refresh failed: {new_report.get('message', '')}")
                st.warning(new_report.get("message", "Safe-height capture did not produce a correction."))
            time.sleep(0.4)
            st.rerun()
        if st.button("Probe Gripper State", use_container_width=True):
            probe = orch.inspect_gripper_after_attempt()
            likely = probe.get("grasp_likely_successful")
            label = (
                "Grasp looks plausible." if likely is True
                else "Gripper likely missed the cube." if likely is False
                else "Gripper state unavailable."
            )
            st.info(f"{label} {probe.get('message', '')}")
            _event(f"gripper probe: {label} {probe.get('message', '')}")

    policy_for_real = st.session_state.policy
    if policy_for_real and policy_for_real.program_path:
        st.divider()
        st.subheader("Real UR5 Assist")
        st.caption(
            "Start launch_all.sh first. For autonomous safe-height correction and retry, run "
            "scripts/run_autonomous_grasp_assist.sh --confirm-real."
        )

with tabs[3]:
    st.write("Active profile")
    st.code(json.dumps({"name": profile_name, **profile}, indent=2), language="json")
    if st.session_state.selection:
        _show_json("Grounding JSON", st.session_state.selection)
    if st.session_state.policy:
        st.write("Command")
        st.code(" ".join(st.session_state.policy.command), language="bash")
