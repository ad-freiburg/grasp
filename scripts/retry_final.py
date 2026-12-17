import datetime
import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

from run_wikidata_query_logs import send_post
from tqdm import tqdm

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = os.path.join(repo, "data", "wikidata-query-logs")
out = "organic-deepseek-v41-flash-classes"
dirs = [
    out,
    "organic-qwen38-flash-next-classes",
    "organic-qwen38-flash-next",
    "organic-deepseek-v41-flash",
    "organic-qwen3-next-80b-a3b",
    "organic-qwen35-27b",
    "organic-qwen36-35b-a3b",
    "organic-qwen36-27b",
    "organic-qwen35-397b",
]
out_dir = os.path.join(base, out)
backup_dir = os.path.join(base, out + "-retry-backup5")
pool_file = os.path.join(base, "_retry5_pool.json")
# 7011 was overloaded by other queries in this window, GRASP queries timed out
win_start = datetime.datetime(2026, 12, 2, 13, 34).timestamp()
win_end = datetime.datetime(2026, 12, 2, 22, 15).timestamp()


def outcome(j):
    o = j.get("output")
    if o:
        return "ok:" + str(o.get("type"))
    return (j.get("error") or {}).get("reason") or "no output"


if not os.path.exists(pool_file):
    answered = set()
    infra = set()
    window = set()
    for d in dirs:
        for f in os.listdir(os.path.join(base, d)):
            if not f.endswith(".json"):
                continue
            idx = int(f[:-5])
            p = os.path.join(base, d, f)
            try:
                o = outcome(json.load(open(p)))
            except Exception:
                continue
            if o == "ok:answer":
                answered.add(idx)
            if d == out:
                if o in ("api", "timeout"):
                    infra.add(idx)
                if win_start <= os.path.getmtime(p) <= win_end:
                    window.add(idx)
    pool = sorted((infra - answered) | window)
    os.makedirs(backup_dir, exist_ok=True)
    moved = 0
    for idx in pool:
        src = os.path.join(out_dir, f"{idx}.json")
        if os.path.exists(src):
            shutil.move(src, os.path.join(backup_dir, f"{idx}.json"))
            moved += 1
    json.dump(pool, open(pool_file, "w"))
    print(
        f"pool {len(pool)} ({len(infra - answered)} api/timeout, {len(window)} window), "
        f"moved {moved} old outputs to backup5",
        flush=True,
    )

pool = json.load(open(pool_file))
todo = [i for i in pool if not os.path.exists(os.path.join(out_dir, f"{i}.json"))]
random.seed(23)
random.shuffle(todo)
wanted = set(todo)
lines = {}
with open(os.path.join(base, "organic.jsonl")) as fh:
    for i, line in enumerate(fh):
        if i in wanted:
            lines[i] = json.loads(line)
print(f"todo {len(todo)} of {len(pool)}", flush=True)

with ThreadPoolExecutor(max_workers=4) as ex:
    futs = (ex.submit(send_post, "http://localhost:12000/run", i, lines[i], 1500) for i in todo)
    for fut in tqdm(as_completed(futs), total=len(todo), desc="Processing"):
        res = fut.result()
        if res is None:
            continue
        idx, result = res
        tmp = os.path.join(out_dir, f".{idx}.json.tmp")
        try:
            with open(tmp, "w") as fh:
                json.dump(result, fh)
            os.replace(tmp, os.path.join(out_dir, f"{idx}.json"))
        except OSError as e:
            print(f"write failed for {idx}: {e}", flush=True)
