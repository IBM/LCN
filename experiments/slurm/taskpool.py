"""A shared task pool for the experiment grids on SLURM.

One *task* is one shell command that uses one CPU for at most about an hour:
one (instance, run, evidence level) of a grid (``run_experiment.py --shard
i/N`` with N = the number of instances, so each shard is one instance), or one
endpoint re-solve (``resolve_uncertified.py run --index i``). A *task file* is
a text file with one command per line; a *queue* is a text file listing task
files in priority order (Phase 1 first).

SLURM jobs (``run_tasks.sh``) run one worker per CPU. A worker repeatedly
claims the next task of the first task file that still has one, runs it, and
marks it done; it stops when the pool is empty or when the job's remaining
wall time is shorter than ``--margin`` (the longest task). The state lives in
``<task file>.state/`` and uses NO lock: ``flock`` does not exclude processes
on different nodes of this cluster's GPFS (two workers rewrote one ``next.tmp``
at once, one crashed, and one task ran on up to 12 workers):

    claim/<i>     "<job id> <restart count>" of the worker that took task i;
                  created atomically (hard link of a writer-unique temporary
                  file, which fails if it exists), so exactly one worker wins
    done/<i>      exit status of task i (written before claim/<i> is removed)
    requeued/<i>  marker: task i must run again (its claim was dropped)
    next          hint, the first index that may be unclaimed (races only
                  make workers re-check a few indices)
    logs/<i>.log  its stdout and stderr

A job that SLURM requeues after a GPU eviction keeps its job id but gets a
higher ``SLURM_RESTART_COUNT``; at start it requeues its own older claims.
``feed`` (run on the login node, light) keeps enough jobs queued to use
``--max-cpus``, requeues claims of jobs that no longer exist, and requeues
orphans (below ``next``, neither claimed, done nor requeued). Tasks are
idempotent: run_experiment.py skips an instance whose record exists and
resolve tasks skip an existing output, so a task run twice in sequence costs
nothing.

    # build the task files of a manifest (lines "<dir> <run> [<ev>] [flags]")
    python experiments/slurm/taskpool.py make experiments/slurm/phase1.txt \
        -o experiments/slurm/tasks/phase1.tasks
    # queue them (priority = order) and feed the cluster
    python experiments/slurm/taskpool.py feed --queue experiments/slurm/queue.txt
    python experiments/slurm/taskpool.py status --queue experiments/slurm/queue.txt

Evidence token of a manifest line: ``0`` / ``K`` (K random atoms, ev<K>), ``q``
(the instance's own query evidence, evq), ``p<NN>`` (ceil(NN/100 * n) atoms,
evp<NN>), ``a<K>`` (K aligned child atoms = 1, eva<K>). Further tokens are
passed to run_experiment.py verbatim (e.g. ``--time-limit 7200``), except
``--use-cache``, which drops the default ``--no-cache``.
"""
import argparse
import glob
import os
import random
import shlex
import signal
import socket
import subprocess
import sys
import time

REPO = "/u/radu/git/LCN"
ENV = "/proj/guardian/radu/envs/lcn"
PY = f"{ENV}/bin/python"
TIME_LIMIT = 3600          # seconds per instance per run (grid tasks)
MEM_GB = 8                 # RLIMIT_AS per instance
EXACT_THRESHOLD = 15


# ----------------------------------------------------------------------
# make: manifest -> task file
# ----------------------------------------------------------------------

def _num_vars(path):
    sys.path.insert(0, os.path.join(REPO, "experiments"))
    from run_experiment import _instance_info  # noqa: E402
    return _instance_info(path)[1]


def _ev_args(tok):
    if tok in (None, "", "0"):
        return "--evidence-atoms 0"
    if tok == "q":
        return "--evidence-sidecar"
    if tok.startswith("p"):
        return f"--evidence-frac {int(tok[1:]) / 100:g}"
    if tok.startswith("a"):
        return f"--evidence-atoms {int(tok[1:])} --evidence-mode aligned"
    return f"--evidence-atoms {int(tok)}"


def make(manifests, out, out_dir="results", exact_threshold=EXACT_THRESHOLD,
         time_limit=TIME_LIMIT):
    sys.path.insert(0, os.path.join(REPO, "experiments"))
    from runs import parse_run  # noqa: E402
    lines = []
    counts = []
    for manifest in manifests:
        with open(manifest) as f:
            spec = [ln.split("#", 1)[0].split() for ln in f]
        for toks in spec:
            if not toks:
                continue
            d, run = toks[0], toks[1]
            ev = toks[2] if len(toks) > 2 else "0"
            # --use-cache (manifest-only token): load the instance's compiled
            # .cn / .vtx instead of passing --no-cache (treewidth sweep: the
            # cells whose compilation alone exceeds the hour are compiled
            # offline by tw_compile.sh; their records go to another
            # --output-dir)
            rest = list(toks[3:])
            use_cache = "--use-cache" in rest
            rest = [t for t in rest if t != "--use-cache"]
            # a per-line --output-dir REPLACES the default (one --output-dir
            # per command: sweep_global.py reads the first)
            line_out = out_dir
            if "--output-dir" in rest:
                j = rest.index("--output-dir")
                line_out = rest[j + 1]
                del rest[j:j + 2]
            extra = " ".join(shlex.quote(t) for t in rest)
            algo, _ = parse_run(run)
            files = sorted(glob.glob(os.path.join(REPO, "benchmarks", d, "**",
                                                  "*.lcn"), recursive=True))
            if not files:
                raise SystemExit(f"{manifest}: no instances in benchmarks/{d}")
            if algo == "exact":
                files = [p for p in files if _num_vars(p) <= exact_threshold]
            n = len(files)
            if n == 0:
                continue
            counts.append((d, run, ev, n))
            base = (f"{PY} experiments/run_experiment.py --input-dir "
                    f"benchmarks/{d} --benchmark {d} --runs {run} "
                    f"--output-dir {line_out} {_ev_args(ev)} "
                    f"--time-limit {time_limit} --memory-limit {MEM_GB} "
                    f"--num-threads 1 {'' if use_cache else '--no-cache '}"
                    f"--exact-threshold {exact_threshold} --verbosity 1")
            if extra:
                base += " " + extra
            for i in range(n):
                lines.append(f"{base} --shard {i}/{n}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.writelines(ln + "\n" for ln in lines)
    print(f"{len(lines)} task(s) from {len(counts)} line(s) -> {out}")
    return counts


def make_resolve(tasks_jsonl, out):
    """One task per entry of a resolve_uncertified.py plan."""
    with open(tasks_jsonl) as f:
        n = sum(1 for ln in f if ln.strip())
    with open(out, "w") as f:
        for i in range(1, n + 1):
            f.write(f"{PY} experiments/resolve_uncertified.py run --tasks "
                    f"{os.path.abspath(tasks_jsonl)} --index {i}\n")
    print(f"{n} resolve task(s) -> {out}")


# ----------------------------------------------------------------------
# state
# ----------------------------------------------------------------------

_UNIQ = f"{socket.gethostname()}.{os.getpid()}"
LOG_ROOT = os.environ.get("LCN_TASK_LOGS",
                          "/proj/guardian/radu/data/lcn_task_logs")


def _is_index(name):
    return name.isdigit()


class Pool:
    """Lock-free task-pool state (see the module docstring)."""

    def __init__(self, task_file):
        self.path = os.path.abspath(task_file)
        self.state = self.path + ".state"
        # Task logs (engine output, up to ~15 MB each) live OFF the home
        # quota: logs/ is a symlink to LOG_ROOT (2026-11-28, 38 GB of logs
        # in the repository hit the /u/radu quota and every task's record
        # write failed).
        os.makedirs(self.state, exist_ok=True)
        logs = os.path.join(self.state, "logs")
        if not os.path.lexists(logs):
            target = os.path.join(LOG_ROOT, os.path.basename(self.state),
                                  "logs")
            os.makedirs(target, exist_ok=True)
            try:
                os.symlink(target, logs)
            except FileExistsError:
                pass
        for sub in ("claim", "done", "requeued", "tmp"):
            os.makedirs(os.path.join(self.state, sub), exist_ok=True)
        self._n = None

    @property
    def n(self):
        if self._n is None:
            with open(self.path) as f:
                self._n = sum(1 for _ in f)
        return self._n

    def command(self, i):
        with open(self.path) as f:
            for k, line in enumerate(f):
                if k == i:
                    return line.rstrip("\n")
        raise IndexError(i)

    # -- primitives ----------------------------------------------------
    def _p(self, *parts):
        return os.path.join(self.state, *parts)

    def _tmp(self, p):
        # Outside the hot claim/ and done/ directories: on GPFS every create
        # in a directory needs that directory's token.
        return os.path.join(self.state, "tmp", f"{os.path.basename(p)}."
                            f"{_UNIQ}.{time.monotonic_ns()}.tmp")

    def _write(self, rel, text):
        """Atomic replace with a writer-unique temporary file."""
        p = self._p(rel)
        tmp = self._tmp(p)
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, p)

    def _create(self, rel, text):
        """Create ``rel`` with ``text`` iff it does not exist (atomic: a hard
        link fails with EEXIST). True if this call created it."""
        p = self._p(rel)
        tmp = self._tmp(p)
        with open(tmp, "w") as f:
            f.write(text)
        try:
            os.link(tmp, p)
            return True
        except FileExistsError:
            return False
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def _rm(self, rel):
        try:
            os.remove(self._p(rel))
        except OSError:
            pass

    def _read_int(self, name, default=0):
        try:
            with open(self._p(name)) as f:
                return int(f.read().strip() or default)
        except (OSError, ValueError):
            return default

    def _indices(self, sub):
        try:
            return {int(x) for x in os.listdir(self._p(sub)) if _is_index(x)}
        except OSError:
            return set()

    # -- claims --------------------------------------------------------
    def _take(self, i, tag):
        """Claim task i; False if someone holds it or it is done."""
        if self.is_done(i) or not self._create(f"claim/{i}", tag):
            return False
        if self.is_done(i):
            # finished (and its claim dropped) between the two checks
            self._rm(f"claim/{i}")
            return False
        return True

    def claim(self, tag, spread=0):
        """Claim a task; returns its index or None. ``tag`` = "job restart".

        The scan covers every index in [next, n). With ``spread`` > 0 it
        starts at a random offset below ``spread`` and wraps around: with
        thousands of workers starting from the same hint, a sequential scan
        is a thundering herd (all race for one index per filesystem round
        trip; 4,800 workers sustained ~7 claims/s)."""
        for i in sorted(self._indices("requeued")):
            ok = self._take(i, tag)
            # Either way the marker is spent: taken now, done, or held by a
            # live worker (requeue drops a claim BEFORE adding the marker).
            self._rm(f"requeued/{i}")
            if ok:
                return i
        h = self._read_int("next")
        n = self.n
        if h >= n:
            return None
        off = random.randrange(min(spread, n - h)) if spread > 0 else 0
        for i in list(range(h + off, n)) + list(range(h, h + off)):
            if (os.path.exists(self._p("claim", str(i)))
                    or self.is_done(i)):
                continue
            if self._take(i, tag):
                if off == 0 and i == h:
                    self._write("next", str(i + 1))
                elif random.random() < 1 / 16:
                    self._advance_hint(h)
                return i
        self._advance_hint(h)
        return None

    def _advance_hint(self, h):
        """Move ``next`` to the first index >= h that is neither done nor
        claimed (from directory listings; a stale value is only slower)."""
        held = self._indices("done") | self._indices("claim")
        i = h
        while i < self.n and i in held:
            i += 1
        if i > self._read_int("next"):
            self._write("next", str(i))

    def is_done(self, i):
        return os.path.exists(self._p("done", str(i)))

    def mark_done(self, i, status):
        self._write(f"done/{i}", str(status))
        self._rm(f"claim/{i}")

    def claims(self):
        out = {}
        for i in self._indices("claim"):
            try:
                with open(self._p("claim", str(i))) as f:
                    tag = f.read().split()
            except OSError:
                continue
            if len(tag) == 2:
                out[i] = tag
        return out

    def requeue(self, idx):
        """Put the claimed tasks ``idx`` back (their job died). The claim is
        dropped first, then the marker added; claim() spends a marker it
        cannot take, so the reverse order could lose a task."""
        for i in idx:
            self._rm(f"claim/{i}")
            if not self.is_done(i):
                self._write(f"requeued/{i}", "")

    def orphans(self):
        """Tasks below ``next`` that are neither done, claimed nor requeued
        (e.g. left by a worker that died between claim and run, or by the old
        lock-based state). Racy by nature; a spurious marker is harmless."""
        nxt = min(self._read_int("next"), self.n)
        held = (self._indices("done") | self._indices("claim")
                | self._indices("requeued"))
        return sorted(set(range(nxt)) - held)

    def counts(self):
        done = len(self._indices("done"))
        running = len(self._indices("claim"))
        return {"tasks": self.n, "done": done, "running": running,
                "left": max(0, self.n - done - running)}


def read_queue(queue):
    with open(queue) as f:
        files = [ln.split("#", 1)[0].strip() for ln in f]
    return [Pool(p if os.path.isabs(p) else os.path.join(REPO, p))
            for p in files if p]


# ----------------------------------------------------------------------
# worker (inside a SLURM job, one per CPU)
# ----------------------------------------------------------------------

_child = None


# A worker that finds the pool empty waits for new task files (e.g. a block
# released later) instead of exiting; it stops after IDLE_EXIT seconds of empty
# pool. Exiting at once left ~3,000 of 4,800 allocated CPUs idle on
# 2026-11-28, until each job's last running task finished.
IDLE_POLL = 60
IDLE_EXIT = 1200


def worker(queue, deadline, margin, slot):
    tag = (f"{os.environ.get('SLURM_JOB_ID', 'local')} "
           f"{os.environ.get('SLURM_RESTART_COUNT', '0')}")

    def _term(signum, frame):
        if _child is not None:
            try:
                os.killpg(_child.pid, signal.SIGTERM)
            except OSError:
                pass
        os._exit(143)
    signal.signal(signal.SIGTERM, _term)

    tmp_root = os.environ.get("TMP_ROOT", "/proj/guardian/radu/data/lcn_tmp")
    n_run = 0
    idle_since = None
    while time.time() + margin < deadline:
        got = None
        try:
            for pool in read_queue(queue):
                i = pool.claim(tag, spread=1024)
                if i is not None:
                    got = (pool, i)
                    break
        except OSError as e:
            # Never let a filesystem hiccup kill the worker (an idle CPU for
            # the rest of the job); retry shortly.
            print(f"slot {slot}: claim failed ({e}); retrying", flush=True)
            time.sleep(5 + 10 * (slot % 7) / 7)
            continue
        if got is None:
            now = time.time()
            idle_since = idle_since or now
            if now - idle_since >= IDLE_EXIT:
                break
            time.sleep(IDLE_POLL + slot % 10)
            continue
        idle_since = None
        pool, i = got
        cmd = pool.command(i)
        tmpdir = os.path.join(tmp_root, f"{tag.replace(' ', '_')}_{slot}_{i}")
        os.makedirs(tmpdir, exist_ok=True)
        env = dict(os.environ, TMPDIR=tmpdir, OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PATH=f"{ENV}/bin:" + os.environ.get("PATH", ""))
        log = os.path.join(pool.state, "logs", f"{i}.log")
        global _child
        with open(log, "a") as lf:
            lf.write(f"=== {time.ctime()} {tag} slot {slot}: {cmd}\n")
            lf.flush()
            _child = subprocess.Popen(["bash", "-c", cmd], cwd=REPO, env=env,
                                      stdin=subprocess.DEVNULL, stdout=lf,
                                      stderr=subprocess.STDOUT,
                                      start_new_session=True)
            rc = _child.wait()
            _child = None
            lf.write(f"=== {time.ctime()} exit {rc}\n")
        subprocess.run(["rm", "-rf", tmpdir], check=False)
        for attempt in range(5):
            try:
                pool.mark_done(i, rc)
                break
            except OSError as e:
                print(f"slot {slot}: mark_done({i}) failed ({e})", flush=True)
                time.sleep(2)
        n_run += 1
    print(f"slot {slot}: {n_run} task(s), stopping "
          f"({'deadline' if time.time() + margin >= deadline else 'empty'})")


def recover_own(queue):
    """At job (re)start: requeue the claims of this job's earlier runs."""
    job = os.environ.get("SLURM_JOB_ID")
    rc = int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0)
    if not job:
        return
    for pool in read_queue(queue):
        stale = [i for i, (j, r) in pool.claims().items()
                 if j == job and int(r) < rc]
        pool.requeue(stale)
        if stale:
            print(f"requeued {len(stale)} task(s) of {pool.path} from restart "
                  f"< {rc}")


# ----------------------------------------------------------------------
# feeder (login node)
# ----------------------------------------------------------------------

def _my_jobs(name):
    out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                          "-o", "%i %j %T %C"], capture_output=True,
                         text=True, check=False).stdout
    jobs = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[1] == name:
            jobs[parts[0]] = (parts[2], int(parts[3]))
    return jobs


# Claim tag of a task held back on purpose (``hold``): workers skip it like
# any claimed task, and recover_dead never requeues it.
HOLD_TAG = "HOLD 0"


def hold(queue, pattern, release=False):
    """Hold (or release) every pending task whose command matches the regex
    ``pattern``: a hold is a claim with tag HOLD_TAG, so running workers of
    any version skip the task. Released tasks become orphans that the
    feeder requeues. Returns the number of tasks changed."""
    import re
    rx = re.compile(pattern)
    n = 0
    for pool in read_queue(queue):
        with open(pool.path) as f:
            cmds = [ln.rstrip("\n") for ln in f]
        claims = pool.claims()
        for i, cmd in enumerate(cmds):
            if not rx.search(cmd) or pool.is_done(i):
                continue
            if release:
                if claims.get(i) == HOLD_TAG.split():
                    pool._rm(f"claim/{i}")
                    n += 1
            elif i not in claims and pool._create(f"claim/{i}", HOLD_TAG):
                n += 1
    return n


def recover_dead(queue, alive):
    n = 0
    for pool in read_queue(queue):
        stale = [i for i, (j, _r) in pool.claims().items()
                 if j not in alive and j != HOLD_TAG.split()[0]]
        pool.requeue(stale)
        orphans = pool.orphans()
        pool.requeue(orphans)
        n += len(stale) + len(orphans)
    return n


def feed(queue, cpus_per_job, max_cpus, walltime, margin, name, once=False,
         dry_run=False, interval=300):
    script = os.path.join(REPO, "experiments", "slurm", "run_tasks.sh")
    h, m, sec = (int(x) for x in walltime.split(":"))
    walltime_s = 3600 * h + 60 * m + sec
    log_dir = os.path.join(REPO, "results", "slurm_logs")
    os.makedirs(log_dir, exist_ok=True)
    while True:
        jobs = _my_jobs(name)
        n_req = recover_dead(queue, set(jobs))
        left = sum(p.counts()["left"] for p in read_queue(queue))
        cpus = sum(c for _st, c in jobs.values())
        pending = sum(1 for st, _c in jobs.values() if st == "PENDING")
        # Enough jobs for the remaining tasks: each pending job will take
        # cpus_per_job tasks at once.
        want = min(max_cpus - cpus,
                   max(0, left - pending * cpus_per_job))
        n_new = max(0, want // cpus_per_job)
        if left > 0 and n_new == 0 and not jobs and want > 0:
            n_new = 1
        print(f"[{time.ctime()}] jobs {len(jobs)} ({pending} pending, "
              f"{cpus} cpus), tasks left {left}, requeued {n_req}, "
              f"submitting {n_new}", flush=True)
        for _ in range(n_new):
            cmd = ["sbatch", "--account=slurm_grp_big_job_lease",
                   "--partition=cpu", "--qos=cpu", "--nodes=1", "--ntasks=1",
                   f"--cpus-per-task={cpus_per_job}", "--mem-per-cpu=8G",
                   f"--time={walltime}", "-J", name, "--requeue",
                   "-o", f"{log_dir}/%x_%j.out", "-e", f"{log_dir}/%x_%j.err",
                   f"--export=ALL,QUEUE={os.path.abspath(queue)},"
                   f"MARGIN={margin},WALLTIME_S={walltime_s}", script]
            if dry_run:
                print("   ", " ".join(cmd))
                continue
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print("   sbatch failed:", r.stderr.strip(), flush=True)
                break
        if once or (left == 0 and not jobs):
            break
        time.sleep(interval)


def status(queue):
    tot = {"tasks": 0, "done": 0, "running": 0, "left": 0}
    for pool in read_queue(queue):
        c = pool.counts()
        for k in tot:
            tot[k] += c[k]
        bad = 0
        for p in glob.glob(os.path.join(pool.state, "done", "*")):
            try:
                with open(p) as f:
                    if f.read().strip() not in ("0",):
                        bad += 1
            except OSError:
                pass
        print(f"{os.path.relpath(pool.path, REPO):60s} {c['done']:6d}/"
              f"{c['tasks']:<6d} running {c['running']:5d} left "
              f"{c['left']:6d} nonzero-exit {bad}")
    print(f"{'total':60s} {tot['done']:6d}/{tot['tasks']:<6d} running "
          f"{tot['running']:5d} left {tot['left']:6d}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("manifests", nargs="+")
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--output-dir", default="results")
    a.add_argument("--time-limit", type=int, default=TIME_LIMIT)
    r = sub.add_parser("make-resolve")
    r.add_argument("tasks_jsonl")
    r.add_argument("-o", "--out", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--queue", required=True)
    w.add_argument("--deadline", type=float, required=True)
    w.add_argument("--margin", type=float, default=4800)
    w.add_argument("--slot", type=int, default=0)
    ro = sub.add_parser("recover-own")
    ro.add_argument("--queue", required=True)
    f = sub.add_parser("feed")
    f.add_argument("--queue", required=True)
    f.add_argument("--cpus-per-job", type=int, default=32)
    f.add_argument("--max-cpus", type=int, default=4800)
    f.add_argument("--walltime", default="6:00:00")
    f.add_argument("--margin", type=float, default=4800,
                   help="seconds: a worker takes no task with less wall time "
                        "left than this (the longest task)")
    f.add_argument("--name", default="lcn_pool")
    f.add_argument("--interval", type=int, default=300)
    f.add_argument("--once", action="store_true")
    f.add_argument("--dry-run", action="store_true")
    h = sub.add_parser("hold")
    h.add_argument("--queue", required=True)
    h.add_argument("--pattern", required=True,
                   help="regex on the task command")
    h.add_argument("--release", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("--queue", required=True)
    args = p.parse_args()
    if args.cmd == "make":
        make(args.manifests, args.out, args.output_dir,
             time_limit=args.time_limit)
    elif args.cmd == "make-resolve":
        make_resolve(args.tasks_jsonl, args.out)
    elif args.cmd == "worker":
        worker(args.queue, args.deadline, args.margin, args.slot)
    elif args.cmd == "recover-own":
        recover_own(args.queue)
    elif args.cmd == "feed":
        feed(args.queue, args.cpus_per_job, args.max_cpus, args.walltime,
             args.margin, args.name, args.once, args.dry_run, args.interval)
    elif args.cmd == "hold":
        print(f"{hold(args.queue, args.pattern, args.release)} task(s) "
              f"{'released' if args.release else 'held'}")
    else:
        status(args.queue)


if __name__ == "__main__":
    main()
