import json
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

sys.path.insert(0, "/home/swalter/phd/grasp-dev-wdql/scripts")
from run_wikidata_query_logs import send_post  # noqa: E402

base = "/home/swalter/phd/grasp-dev-wdql/data/wikidata-query-logs"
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
backup_dir = os.path.join(base, out + "-retry-backup4")
sample_dir = os.path.join(base, "sample-noanswer-deepseek-v41-flash-classes")
pool_file = os.path.join(base, "_retry4_pool.json")


def outcome(j):
    o = j.get("output")
    if o:
        return "ok:" + str(o.get("type"))
    return (j.get("error") or {}).get("reason") or "no output"


if not os.path.exists(pool_file):
    answered = set()
    seen = set()
    for d in dirs:
        for f in os.listdir(os.path.join(base, d)):
            if not f.endswith(".json"):
                continue
            idx = int(f[:-5])
            seen.add(idx)
            try:
                if outcome(json.load(open(os.path.join(base, d, f)))) == "ok:answer":
                    answered.add(idx)
            except Exception:
                pass
    pool = sorted(seen - answered)
    # sample answers count as done for this pass
    os.makedirs(backup_dir, exist_ok=True)
    moved = copied = 0
    for idx in pool:
        src = os.path.join(out_dir, f"{idx}.json")
        if os.path.exists(src):
            shutil.move(src, os.path.join(backup_dir, f"{idx}.json"))
            moved += 1
        smp = os.path.join(sample_dir, f"{idx}.json")
        if os.path.exists(smp) and outcome(json.load(open(smp))) == "ok:answer":
            shutil.copy(smp, src)
            copied += 1
    json.dump(pool, open(pool_file, "w"))
    print(f"pool {len(pool)}, moved {moved} old outputs to backup4, copied {copied} sample answers", flush=True)

pool = json.load(open(pool_file))
todo = [i for i in pool if not os.path.exists(os.path.join(out_dir, f"{i}.json"))]
random.seed(22)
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
