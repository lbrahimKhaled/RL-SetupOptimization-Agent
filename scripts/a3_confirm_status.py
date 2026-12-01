"""A3-confirm progress and ETA from the files on disk (standard library only; no OCD, nothing is written).

    python scripts/a3_confirm_status.py [--root runs/a2_pilot] [--window-min 60]

Search (root a3_confirm): per run the batches done and evaluations made, jobs finished of the 640 distinct jobs of the
pre-registration (5 repeats x (8 shared batch-1 jobs + 3 methods x 40)); S5 (root a3_s5confirm): jobs finished of its
list (170). Throughput = finished jobs per hour from the A2 scheduler's launch_log.jsonl (end events) in the last
--window-min minutes (UTC stamps; entries of the first machine count, so after a hand-over the first hour is mixed);
ETA = jobs left / throughput. A job directory without a valid result.json (killed mid-run) is not finished.
"""
import argparse
import datetime
import json
from pathlib import Path

SEARCH_JOBS, S5_JOBS = 640, 170


def jobs_done(root):
    n = 0
    for d in (root / 'jobs').glob('*') if (root / 'jobs').is_dir() else []:
        try:
            if json.loads((d / 'result.json').read_text())['job'] == d.name.rsplit('_', 1)[-1]:
                n += 1
        except (OSError, ValueError, KeyError):
            pass
    return n


def throughput(root, window_min, now):
    """(ok jobs ended in the window, window hours actually covered)."""
    p = root / 'launch_log.jsonl'
    ends = []
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            e = json.loads(line)
            if e.get('event') == 'end' and e.get('ok'):
                ends.append(datetime.datetime.strptime(e['t'], '%Y-%m-%d %H:%M:%SZ').replace(tzinfo=datetime.timezone.utc))
        except (ValueError, KeyError):
            pass
    recent = [t for t in ends if (now - t).total_seconds() <= window_min * 60]
    return len(recent), (min(window_min * 60, (now - min(recent)).total_seconds()) / 3600 if recent else 0.)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1] / 'runs/a2_pilot'))
    ap.add_argument('--window-min', type=float, default=60.)
    a = ap.parse_args()
    out = Path(a.root)
    now = datetime.datetime.now(datetime.timezone.utc)
    conf, s5 = out / 'a3_confirm', out / 'a3_s5confirm'
    print(f'{now:%Y-%m-%d %H:%M:%S}Z')
    for p in sorted((conf / 'state').glob('*/run.json')):
        st = json.loads(p.read_text())
        done = sorted(int(b) for b, v in st['batches'].items() if v.get('done'))
        print(f"  {st['method']:<14} r{st['repeat']}  batches done {done or '-'}  evals {len(st['evals'])}/{st['budget']}")
    n_search = jobs_done(conf)
    n_s5 = jobs_done(s5)
    s5_total = S5_JOBS
    lst = s5 / 'lists/s5_final.json'
    if lst.exists():
        s5_total = json.loads(lst.read_text())['n_jobs']
    left = max(SEARCH_JOBS - n_search, 0) + max(s5_total - n_s5, 0)
    print(f'search jobs finished {n_search}/{SEARCH_JOBS}; S5 jobs finished {n_s5}/{s5_total}' +
          ('' if lst.exists() else ' (list not planned yet)'))
    for name, root in (('search', conf), ('S5', s5)):
        done, partial = 0, []
        for d in sorted((root / 'jobs').glob('*')) if (root / 'jobs').is_dir() else []:
            ok = False
            try:
                ok = json.loads((d / 'result.json').read_text())['job'] == d.name.rsplit('_', 1)[-1]
            except (OSError, ValueError, KeyError):
                pass
            if not ok:
                partial.append(d.name)
        if partial:
            print(f'  {name}: {len(partial)} job directories without a result yet (running now, or killed: they are redone)')
    n, hours = throughput(conf if n_search < SEARCH_JOBS else s5, a.window_min, now)
    if n >= 3 and hours > 0:
        rate = n / hours
        eta = left / rate
        print(f'throughput {rate:.0f} jobs/h (last {hours * 60:.0f} min); {left} jobs left -> ETA {eta:.1f} h '
              f'({(now + datetime.timedelta(hours=eta)):%Y-%m-%d %H:%M}Z)')
    else:
        print(f'{left} jobs left; too few jobs finished in the last {a.window_min:.0f} min for a throughput (Mac: ~125 jobs/h)')
    cmp_ = s5 / 'comparison.txt'
    if cmp_.exists():
        print(f'comparison: {cmp_}')


if __name__ == '__main__':
    main()
