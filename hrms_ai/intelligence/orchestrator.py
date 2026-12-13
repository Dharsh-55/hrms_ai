"""Multi-agent orchestrator: one entry point, deterministic agents with clear
responsibilities (no LLM agents). Each agent writes an AI Analysis Run."""
from .agents.performance import PerformanceAgent
from .agents.attendance import AttendanceAgent
from .agents.recruitment import RecruitmentAgent

AGENTS = {
    "performance": PerformanceAgent,
    "attendance": AttendanceAgent,
    "recruitment": RecruitmentAgent,
}


def get_agent(key, **kw):
    if key not in AGENTS:
        raise ValueError(f"Unknown agent {key}")
    return AGENTS[key](**kw) if key != "recruitment" else AGENTS[key]()


def run_full_cycle(period_start=None, period_end=None):
    """Attendance first (cheap signals), then performance; recruitment is
    independent and triggered per opening."""
    att = AttendanceAgent(period_start, period_end).run()
    perf = PerformanceAgent(period_start, period_end).analyse_many()
    return {"attendance_run": att["run"], "performance_run": perf["run"],
            "analysed": len(perf["results"])}


def run_attendance(period_start=None, period_end=None):
    r = AttendanceAgent(period_start, period_end).run()
    return {"run": r["run"], "alerts": sum(len(x["alerts"]) for x in r["results"])}


def run_performance(period_start=None, period_end=None):
    r = PerformanceAgent(period_start, period_end).analyse_many()
    return {"run": r["run"], "analysed": len(r["results"])}
