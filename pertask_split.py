"""Per-task SR: all-time vs recent (post-resume). Run in container:
   docker exec ppo_v25_full bash -lc "cd /workspace/webagent_rl_plus && python3 pertask_split.py"
Recent = episodes after the resume timestamp. n_recent shows reliability —
a recent SR over <15 episodes is noisy, treat with caution.
"""
import sqlite3, time, sys, os

_run = os.environ.get("PERTASK_RUN", "v25f")
DB = f"/workspace/webagent_rl_plus/curriculum_{_run}.db"
# Resume happened ~06:07 on 2026-06-04. Use a cutoff = now - N hours, or pass epoch.
# Default: episodes from the last 3 hours (covers post-resume run).
CUTOFF_HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
cutoff = time.time() - CUTOFF_HOURS * 3600

db = sqlite3.connect(DB)
total = db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
recent_total = db.execute("SELECT COUNT(*) FROM episodes WHERE timestamp > ?", (cutoff,)).fetchone()[0]
print(f"total episodes: {total} | recent (last {CUTOFF_HOURS}h): {recent_total}")
print(f"{'task':28s} {'all_SR':>7s} {'n_all':>6s} | {'recent_SR':>9s} {'n_rec':>6s}  flag")
print("-" * 70)

rows = db.execute("""
  SELECT task_id,
         COUNT(*) AS n_all,
         SUM(success) AS s_all,
         SUM(CASE WHEN timestamp > ? THEN 1 ELSE 0 END) AS n_rec,
         SUM(CASE WHEN timestamp > ? THEN success ELSE 0 END) AS s_rec
  FROM episodes GROUP BY task_id
  ORDER BY (SUM(CASE WHEN timestamp > ? THEN success ELSE 0 END)*1.0 /
            NULLIF(SUM(CASE WHEN timestamp > ? THEN 1 ELSE 0 END),0)) DESC
""", (cutoff, cutoff, cutoff, cutoff)).fetchall()

for tid, n_all, s_all, n_rec, s_rec in rows:
    sr_all = (s_all or 0) / n_all * 100 if n_all else 0
    sr_rec = (s_rec or 0) / n_rec * 100 if n_rec else float('nan')
    rec_str = f"{sr_rec:8.1f}%" if n_rec else "      n/a"
    # relevance flag
    if not n_rec:
        flag = "no recent data"
    elif n_rec < 15:
        flag = "LOW n - noisy"
    else:
        delta = sr_rec - sr_all
        flag = f"Δ{delta:+.0f}pp vs all"
    print(f"{tid:28s} {sr_all:6.1f}% {n_all:6d} | {rec_str} {n_rec:6d}  {flag}")
