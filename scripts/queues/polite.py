"""Run one command on a shared GPU only while nobody else uses it; yield immediately when someone does.

  python scripts/queues/polite.py [--share NEED_MB] -- <command ...>

Default (yield mode, for GPUs we may only borrow):

1. Wait until the GPU has had no foreign compute process and < FREE_MB used for FREE_WINDOW seconds.
2. Start the command in its own process group.
3. Every POLL seconds, list the GPU compute processes; any process outside our group (another user, or another of
   our own sessions) -> SIGTERM the whole group, SIGKILL after 10 s, log "YIELD", go back to 1 and rerun from scratch.
--share NEED_MB (for a GPU we may hold long-term while other jobs of the same user also run on it): wait until
NEED_MB has been free for FREE_WINDOW seconds, then run once and never yield.
Exit code = the command's exit code once it finishes without being preempted.
"""
import os
import signal
import subprocess
import sys
import time

POLL, FREE_WINDOW, FREE_MB = 10, int(os.environ.get("POLITE_WINDOW", 600)), 2000
MAX_HOLD, BREAK, PAUSE_CODE = int(os.environ.get("POLITE_MAX_HOLD", 3 * 3600)), int(os.environ.get("POLITE_BREAK", 600)), 75
_dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
SEL = ["-i", _dev] if _dev.isdigit() else []
if SEL:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def log(msg):
    print(f"[polite {time.strftime('%m-%d %H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def gpu_procs():
    out = subprocess.run(["nvidia-smi", *SEL, "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]


def gpu_used_mb():
    out = subprocess.run(["nvidia-smi", *SEL, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(x) for x in out.split() if x.strip().isdigit())


def pgid(pid):
    try:
        return os.getpgid(pid)
    except (ProcessLookupError, PermissionError):
        return None


def foreign(ours):
    return [p for p in gpu_procs() if pgid(p) != ours]


def gpu_free_mb():
    out = subprocess.run(["nvidia-smi", *SEL, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return min(int(x) for x in out.split() if x.strip().isdigit())


def _hold_file():
    return os.path.expanduser(f"~/.polite_hold_{_dev or 'all'}")


def hold_start():
    """start of our current continuous hold on this GPU, or None if the GPU has been ours-free for >= BREAK."""
    try:
        start, last_end = (float(x) for x in open(_hold_file()).read().split())
    except (OSError, ValueError):
        return None
    if last_end and time.time() - last_end >= BREAK:
        return None
    return start


def set_hold(start, last_end=0.0):
    with open(_hold_file(), "w") as f:
        f.write(f"{start} {last_end}")


def take_break(reason):
    log(f"3h rule: {reason}; leaving the GPU free for {BREAK // 60} min")
    time.sleep(BREAK)
    set_hold(0.0, time.time() - BREAK)


def before_job(est_min):
    """apply the 3-hour rule before a job; returns minutes left in the hold for this job."""
    h = hold_start()
    if h and time.time() - h + est_min * 60 > MAX_HOLD:
        take_break(f"held {(time.time() - h) / 3600:.1f} h, next job ~{est_min:.0f} min")
        h = None
    if not h:
        h = time.time()
    set_hold(h)
    return max((MAX_HOLD - (time.time() - h)) / 60 - 5, 10)


def job_env(left_min):
    return {**os.environ, "P2G_TIME_BUDGET": f"{left_min:.0f}",
            "P2G_MEM_FRACTION": os.environ.get("P2G_MEM_FRACTION", "0.45"), "TF_FORCE_GPU_ALLOW_GROWTH": "true"}


def wait_free(need_mb=None):
    free_since = None
    while True:
        busy = gpu_free_mb() < need_mb if need_mb else (foreign(None) or gpu_used_mb() >= FREE_MB)
        if busy:
            free_since = None
        elif free_since is None:
            free_since = time.time()
        elif time.time() - free_since >= FREE_WINDOW:
            return
        time.sleep(POLL)


def main():
    cut = sys.argv.index("--")
    cmd, opts = sys.argv[cut + 1:], sys.argv[1:cut]
    share = int(opts[opts.index("--share") + 1]) if "--share" in opts else None
    est = float(opts[opts.index("--est") + 1]) if "--est" in opts else 45.0
    if share:
        while True:
            log(f"share mode: waiting for {share} MB free: {' '.join(cmd)[:120]}")
            wait_free(share)
            left = before_job(est)
            log(f"start (hold budget {left:.0f} min)")
            rc = subprocess.call(cmd, env=job_env(left))
            set_hold(hold_start() or time.time(), time.time())
            if rc != PAUSE_CODE:
                sys.exit(rc)
            take_break("job paused itself at its time budget")
    attempt = 0
    while True:
        attempt += 1
        log(f"waiting for a free GPU (attempt {attempt}): {' '.join(cmd)[:120]}")
        wait_free()
        left = before_job(est)
        log(f"start (hold budget {left:.0f} min)")
        proc = subprocess.Popen(cmd, start_new_session=True, env=job_env(left))
        ours = proc.pid  # session leader: pgid == pid
        yielded = False
        while proc.poll() is None:
            time.sleep(POLL)
            other = foreign(ours)
            if other and proc.poll() is None:
                log(f"YIELD: foreign GPU process(es) {other}")
                os.killpg(ours, signal.SIGTERM)
                for _ in range(10):
                    if proc.poll() is not None:
                        break
                    time.sleep(1)
                if proc.poll() is None:
                    os.killpg(ours, signal.SIGKILL)
                proc.wait()
                yielded = True
        set_hold(hold_start() or time.time(), time.time())
        if yielded:
            set_hold(0.0, time.time() - BREAK)  # we left the GPU to someone else: the hold is over
        elif proc.returncode == PAUSE_CODE:
            take_break("job paused itself at its time budget")
            attempt = 0
        else:
            log(f"done, exit {proc.returncode}")
            sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
