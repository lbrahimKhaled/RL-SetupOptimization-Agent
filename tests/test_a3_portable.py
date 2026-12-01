"""A3-confirm on another machine (the lab Windows PC): stored absolute paths are located, not rewritten (rlsetup.a2.paths);
the protocol / manifest checks ignore where a checkout sits but refuse every real change; the scheduler, check and bundle
scripts behave on Windows conventions; the PowerShell chain keeps the steps of the bash chain. Nothing here needs OCD or a
Windows machine; the real-tree read-only check skips when the stored roots or the sf70h_f1 car are absent."""
import copy
import json
import os
import re
import sys
import zipfile
from pathlib import Path
import pytest

from rlsetup.a2 import config as C, paths
from rlsetup.a2.config import DriverSource
from rlsetup.a3 import s1

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import a2_pilot       # noqa: E402
import a3_search      # noqa: E402
import a3_confirm_bundle as bundle   # noqa: E402

MAC = '/Users/someone/Documents/RL-SetupOptimization-Agent'
MAC_WT = '/Users/someone/Documents/RL-SetupOptimization-Agent-a2'
WIN = 'C:\\Users\\lab\\work\\RL-SetupOptimization-Agent-a2'


# --- paths -----------------------------------------------------------------------------------------------------------
def test_localize_keeps_an_existing_path_and_finds_the_checkout_copy_of_a_stored_one(tmp_path):
    here = tmp_path / 'rl'
    f = here / 'runs/mac/D2/x/config.json'
    f.parent.mkdir(parents=True)
    f.write_text('{}')
    other = tmp_path / 'elsewhere.json'
    other.write_text('{}')
    assert paths.localize(other, here) == other                                   # exists as given: untouched
    for stored in (f'{MAC}/runs/mac/D2/x/config.json', f'{MAC_WT}/runs/mac/D2/x/config.json',
                   'C:\\Users\\lab\\RL-SetupOptimization-Agent\\runs\\mac\\D2\\x\\config.json'):
        assert paths.localize(stored, here) == f                                  # POSIX and Windows forms, repo or worktree
    assert paths.localize('runs/mac/D2/x/config.json', here) == f                 # relative: below the checkout
    gone = f'{MAC}/runs/nowhere.json'
    assert paths.localize(gone, here) == Path(gone)                               # not found: as given, the caller's open() fails


def test_localize_strict_never_falls_back_to_the_stored_path(tmp_path, monkeypatch):
    here = tmp_path / 'rl'
    here.mkdir()
    real = tmp_path / 'RL-SetupOptimization-Agent' / 'data.json'                 # a file that exists at its stored path
    real.parent.mkdir()
    real.write_text('{}')
    assert paths.localize(real, here) == real
    monkeypatch.setenv('A3_LOCALIZE_STRICT', '1')
    assert paths.localize(real, here) == real and not (here / 'data.json').exists()   # strict: looked for below `here` only
    (here / 'data.json').write_text('{}')
    assert paths.localize(real, here) == here / 'data.json'


def test_localize_sibling_checkout(tmp_path):
    main, wt = tmp_path / 'RL-SetupOptimization-Agent', tmp_path / 'RL-SetupOptimization-Agent-a2'
    (main / 'runs').mkdir(parents=True)
    wt.mkdir()
    (main / 'runs/a.json').write_text('{}')
    assert paths.localize(f'{MAC}/runs/a.json', wt) == main / 'runs/a.json'      # data kept in the main checkout next door


def test_canonical_and_normalize_equate_checkouts_not_values():
    a = {'driver': {'config_path': f'{MAC}/runs/mac/D2/r6b/config.json', 'sha': 'x'},
         'prep': {'path': f'{MAC}/runs/a2_pilot/a3_s4a/s4a_result.json'}, 'ocd': 'not a path', 'n': 3,
         'list': [f'{MAC_WT}/runs/a.json']}
    b = copy.deepcopy(a)
    b['driver']['config_path'] = f'{WIN}\\runs\\mac\\D2\\r6b\\config.json'
    b['prep']['path'] = 'C:/Users/lab/work/RL-SetupOptimization-Agent/runs/a2_pilot/a3_s4a/s4a_result.json'
    b['list'] = ['D:\\x\\RL-SetupOptimization-Agent\\runs\\a.json']
    assert paths.normalize(a) == paths.normalize(b)
    assert paths.normalize(a)['driver']['config_path'] == '<REPO>/runs/mac/D2/r6b/config.json'
    b['driver']['sha'] = 'y'
    assert paths.normalize(a) != paths.normalize(b)
    c = copy.deepcopy(a)
    c['driver']['config_path'] = f'{MAC}/runs/mac/D2/r6b/OTHER.json'
    assert paths.normalize(a) != paths.normalize(c)                               # another file is another value
    # a checkout whose folder has another name: the prefix REPO_ROOT counts
    assert paths.canonical('C:\\rl\\a2\\runs\\x.json', Path('C:/rl/a2')) == '<REPO>/runs/x.json'
    assert paths.canonical('relative/x.json') == 'relative/x.json' and paths.canonical(5) == 5


# --- driver source -----------------------------------------------------------------------------------------------------
def driver(cfg_path, ckpt_path, cfg_sha='0' * 64, ck_sha='1' * 64):
    return DriverSource(name='d', config_path=cfg_path, checkpoint_path=ckpt_path, config_sha256=cfg_sha,
                        checkpoint_sha256=ck_sha)


def test_driver_source_accepts_either_absolute_form_and_keeps_it_verbatim():
    for a, b in ((f'{MAC}/runs/c.json', f'{MAC}/runs/c.zip'), ('C:\\x\\c.json', 'C:\\x\\c.zip')):
        d = driver(a, b)
        assert C.config_from_dict(C.A2Config(driver=d).to_dict()).to_dict()['driver']['config_path'] == a   # identity unchanged
    with pytest.raises(ValueError, match='absolute'):
        driver('runs/c.json', f'{MAC}/runs/c.zip')


def test_driver_source_loads_the_checkout_copy_and_still_checks_the_hashes(tmp_path, monkeypatch):
    import hashlib
    here = tmp_path / 'rl'
    (here / 'runs/mac/D2/x').mkdir(parents=True)
    cfg, ck = b'{"env": {}}', b'checkpoint'
    (here / 'runs/mac/D2/x/config.json').write_bytes(cfg)
    (here / 'runs/mac/D2/x/best.zip').write_bytes(ck)
    monkeypatch.setattr(paths, 'REPO_ROOT', here)
    sha = lambda b: hashlib.sha256(b).hexdigest()       # noqa: E731
    d = driver(f'{MAC}/runs/mac/D2/x/config.json', f'{MAC}/runs/mac/D2/x/best.zip', sha(cfg), sha(ck))
    config, ckpt = d.load_inputs()
    assert config == {'env': {}} and ckpt == here / 'runs/mac/D2/x/best.zip'
    bad = driver(f'{MAC}/runs/mac/D2/x/config.json', f'{MAC}/runs/mac/D2/x/best.zip', sha(cfg), sha(b'other'))
    with pytest.raises(ValueError, match='checkpoint SHA-256 mismatch'):
        bad.load_inputs()                                                          # a wrong file is refused, not trusted


# --- protocol / manifest checks ----------------------------------------------------------------------------------------
def protocol_of(prefix):
    return {'stage': 'S', 'k_star': 10000, 'driver': {'config_path': f'{prefix}/runs/mac/D2/c.json', 'config_sha256': 'aa'},
            's4': {'prep': {'s4a': {'path': f'{prefix}/runs/a2_pilot/a3_s4a/r.json', 'arm': 'lcb_1'}}, 'bar_s': .4}}


def test_protocol_diff_ignores_a_moved_checkout_but_not_a_changed_value():
    base = protocol_of(MAC)
    assert a3_search.protocol_diff(protocol_of(WIN.replace('-a2', '').replace('\\', '/')), base) == []
    assert a3_search.protocol_diff(protocol_of(WIN), base) == []
    bad = protocol_of(WIN)
    bad['driver']['config_sha256'] = 'bb'
    bad['k_star'] = 5000
    assert a3_search.protocol_diff(bad, base) == ['driver', 'k_star']
    bad = protocol_of(WIN)
    bad['s4']['prep']['s4a']['path'] = f'{WIN}\\runs\\a2_pilot\\a3_s4a\\other.json'      # another file: a difference
    assert a3_search.protocol_diff(bad, base) == ['s4.prep']


def spec(i, q1=-3.0, cfg_path=f'{MAC}/runs/mac/D2/c.json'):
    return {'job_id': f'{i:012x}', 'group': 'g', 'name': f'n{i}', 'seed': i, 'finetune': True, 'physical': [float(i), 2.],
            'p': [.1, .2], 'critic': {'q1': q1, 'q2': q1 - 1}, 'source': {'rule': 'x'}, 'tag': 't',
            'config': {'driver': {'config_path': cfg_path, 'config_sha256': 'aa'}}}


def test_freeze_manifest_accepts_the_same_manifest_from_another_machine(tmp_path):
    p = tmp_path / 'round_b3.json'
    specs, prot = [spec(1), spec(2)], protocol_of(MAC)
    m = s1.freeze_manifest(p, specs, prot, now='t')
    # the other machine: its checkout paths, the critic's float32 digits
    other = [spec(1, q1=-3.0 + 3e-5, cfg_path=f'{WIN}\\runs\\mac\\D2\\c.json'), spec(2, q1=-3.0 - 2e-5)]
    assert s1.manifest_sha256(other, protocol_of(WIN)) != m['manifest_sha256']
    got = s1.freeze_manifest(p, other, protocol_of(WIN))
    assert got['manifest_sha256'] == m['manifest_sha256'] and got['created_utc'] == 't'    # the stored one stays the identity
    assert s1.check_manifest(p, other, protocol_of(WIN))[0] == 'equivalent'
    assert s1.check_manifest(p, specs, prot)[0] == 'identical'
    assert s1.check_manifest(tmp_path / 'none.json', specs, prot)[0] == 'absent'


@pytest.mark.parametrize('what', ['physical', 'seed', 'critic_far', 'config_hash', 'protocol_value', 'driver_path_other_file'])
def test_freeze_manifest_still_refuses_real_changes_from_another_machine(tmp_path, what):
    p = tmp_path / 'm.json'
    specs, prot = [spec(1), spec(2)], protocol_of(MAC)
    s1.freeze_manifest(p, specs, prot, now='t')
    new, nprot = [spec(1, cfg_path=f'{WIN}\\runs\\mac\\D2\\c.json'), spec(2)], protocol_of(WIN)
    if what == 'physical':
        new[0]['physical'] = [9., 2.]
    elif what == 'seed':
        new[1]['seed'] = 77
    elif what == 'critic_far':
        new[0]['critic']['q1'] += 0.5
    elif what == 'config_hash':
        new[0]['config']['driver']['config_sha256'] = 'bb'
    elif what == 'protocol_value':
        nprot['k_star'] = 5000
    elif what == 'driver_path_other_file':
        new[0]['config']['driver']['config_path'] = f'{WIN}\\runs\\mac\\D2\\OTHER.json'
    with pytest.raises(SystemExit, match='not overwritten'):
        s1.freeze_manifest(p, new, nprot)
    assert s1.check_manifest(p, new, nprot)[0] == 'differs'


# --- scheduler and check on Windows conventions --------------------------------------------------------------------------
def test_scheduler_environment_is_portable(monkeypatch):
    assert a2_pilot.ENV['PYTHONPATH'].split(os.pathsep) == [str(C.OCD_F1_WORKTREE), str(a2_pilot.REPO)]
    assert Path(a2_pilot.PY).exists()                              # .venv/bin/python on the Mac, else this interpreter
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert a2_pilot.actor_a1_alive() is False                      # no pgrep there


def test_job_inventory_counts_only_finished_jobs(tmp_path):
    jobs = tmp_path / 'jobs'
    for name, content in (('a_x_s1_aaaaaaaaaaaa', {'job': 'aaaaaaaaaaaa'}),          # finished
                          ('a_x_s2_bbbbbbbbbbbb', None),                              # killed: no result.json
                          ('a_x_s3_cccccccccccc', {'job': 'dddddddddddd'})):          # result of another job: not this one's
        (jobs / name).mkdir(parents=True)
        (jobs / name / 'job.log').write_text('start')
        if content is not None:
            (jobs / name / 'result.json').write_text(json.dumps(content))
    done, partial = a3_search.job_inventory(tmp_path)
    assert done == {'aaaaaaaaaaaa': 'a_x_s1_aaaaaaaaaaaa'} and partial == ['a_x_s2_bbbbbbbbbbbb', 'a_x_s3_cccccccccccc']
    s_done = {'group': 'a', 'name': 'x', 'seed': 2, 'job_id': 'bbbbbbbbbbbb'}
    assert not a2_pilot.done(tmp_path, s_done)                     # the scheduler drives it again


def test_state_and_cache_writes_retry_a_locked_destination_on_windows(tmp_path, monkeypatch):
    """Windows refuses os.replace onto a file another process has open (a status reader, a job reading a shared cache
    entry); the writes of the run state and of the per-setup caches go through runs.replace_file, which retries."""
    pytest.importorskip('ocd_lap')
    from rlsetup.a3.search import RunState
    from rlsetup.a2 import tables
    real, calls = os.replace, {'n': 0}

    def locked_twice(src, dst):
        calls['n'] += 1
        if calls['n'] <= 2:
            raise PermissionError(32, 'in use')
        return real(src, dst)
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setattr(os, 'replace', locked_twice)
    RunState('turbo', 5).save(tmp_path / 'state/run.json')
    assert json.loads((tmp_path / 'state/run.json').read_text())['repeat'] == 5 and calls['n'] == 3
    calls['n'] = 0
    tables._atomic(tmp_path / 'cache/x.json', lambda p: Path(p).write_text('{"a": 1}'))
    assert json.loads((tmp_path / 'cache/x.json').read_text()) == {'a': 1} and calls['n'] == 3
    run_py = (REPO / 'scripts/a3_search.py').read_text()
    assert 'replace_file(tmp, self.dir' in run_py and 'tmp.replace(' not in run_py       # the method pickles too


def test_platform_check_compares_two_machines_and_flags_only_gross_differences(tmp_path):
    import a3_confirm_platform_check as pc

    def result(label, qss=82.65, frozen=(84.7, 84.8), wall=300.):
        return {'job': 'aaaaaaaaaaaa', 'qss_lap_s': qss, 'line_qss_lap_s': 77.8, 'wall_s': wall, 'tables': {'cache_key': 'k'},
                'frozen_report': {'flying_s': list(frozen)},
                'snapshots': [{'step': 10000, 'label': {'reliable': label is not None, 'mean7_s': label, 'n_clean': 7, 'attempts': 8},
                               'report': {'mean_flying_s': 84.6, 'flying_s': [84.6], 'n_flying': 1}}]}
    spec = {'group': 'a3s3', 'name': 'xabc', 'seed': 1500, 'job_id': 'aaaaaaaaaaaa'}
    for root, r in ((tmp_path / 'mac', result(86.9)), (tmp_path / 'pc', result(87.2, qss=82.65 + 1e-9))):
        d = pc.jobdir(root, spec)
        d.mkdir(parents=True)
        (d / 'result.json').write_text(json.dumps(r))
    text, flags = pc.compare([spec], tmp_path / 'mac', tmp_path / 'pc')
    assert flags == [] and '+0.300' in text                                      # a draw 0.3 s away is seed noise
    (pc.jobdir(tmp_path / 'pc', spec) / 'result.json').write_text(json.dumps(result(88.5, qss=82.7, frozen=(85.5, 85.6))))
    _, flags = pc.compare([spec], tmp_path / 'mac', tmp_path / 'pc')
    assert len(flags) == 3 and any('label diff' in f for f in flags) and any('QSS lap' in f for f in flags) \
        and any('frozen' in f for f in flags)
    (pc.jobdir(tmp_path / 'pc', spec) / 'result.json').write_text(json.dumps(result(None)))
    assert 'one machine only' in pc.compare([spec], tmp_path / 'mac', tmp_path / 'pc')[1][0]
    assert pc.compare([spec], tmp_path / 'mac', tmp_path / 'nowhere')[1] == ['xabc s1500: no result']
    assert pc.SIGMA_SEED_S == pytest.approx(json.loads((REPO / 'runs/a2_pilot/a3_s1/analysis/s1_analysis.json').read_text())
                                            ['d3_by_step']['10000']['sigma_seed_s']) if (REPO / 'runs/a2_pilot/a3_s1/analysis/s1_analysis.json').exists() else True


def _can_check():
    try:
        import ocd_lap.cars     # noqa: F401
        return (REPO / 'runs/a2_pilot/a3_confirm/protocol.json').exists() and (REPO / 'runs/a2_pilot/a3_fix/protocol.json').exists()
    except Exception:
        return False


@pytest.mark.skipif(not _can_check(), reason='needs the stored a3_confirm / a3_fix roots and the sf70h_f1 car (PYTHONPATH)')
def test_check_on_the_stored_root_writes_nothing_and_starts_nothing(capsys):
    root = a3_search.CONFIRM_ROOT.resolve()
    before = sorted((p.relative_to(root).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
                    for p in root.rglob('*') if p.is_file())
    args = a3_search.resolve_args(__import__('argparse').Namespace(
        cmd='check', root=None, smoke=False, smoke_batches=2, clone_from=None, confirm=True, methods=None, repeats=None,
        procs=8, procs_max=8, final_extra=None))
    try:
        a3_search.cmd_check(args)
    except SystemExit as e:                                       # only the checks that depend on this machine may fail
        assert 'git works' in str(e) or 'ocd_lap' in str(e) or 'ocd_native' in str(e), str(e)
    out = capsys.readouterr().out
    assert 'frozen-protocol guard and seed check' in out and 'job ids reproduced' in out and 'FAIL] protocol' not in out
    after = sorted((p.relative_to(root).as_posix(), p.stat().st_mtime_ns, p.stat().st_size)
                   for p in root.rglob('*') if p.is_file())
    assert before == after


# --- the bundle -------------------------------------------------------------------------------------------------------------
def test_bundle_finalize_lists_are_the_d1_sources():
    assert tuple(rel for _, rel in s1.D1_SOURCES) == bundle.FINALIZE_LISTS
    jobs_root = {rel: root for root, rel in s1.D1_SOURCES}
    # the pack rule: jobs of a list sit in the root named like its folder, except the r6b_local screen (root r6b)
    assert {rel: ('r6b' if rel.split('/')[0] == 'r6b_local' else rel.split('/')[0]) for rel in bundle.FINALIZE_LISTS} == jobs_root


def make_repo(root, n_done=3, n_partial=1):
    """A miniature a3-actor-fix worktree with every file the bundle collects."""
    def put(rel, obj='{}'):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(obj if isinstance(obj, str) else json.dumps(obj))
        return p
    A2 = 'runs/a2_pilot'
    put(f'{A2}/a3_confirm/protocol.json', {'protocol': {}})
    put(f'{A2}/a3_confirm/launch_log.jsonl', '{}\n')
    put(f'{A2}/a3_confirm/lists/round_b1.json', {'jobs': []})
    put(f'{A2}/a3_confirm/state/turbo_r5/run.json', {'x': 1})
    put(f'{A2}/a3_confirm/state/turbo_r5/method_b2_told.pkl', 'pkl')
    put(f'{A2}/a3_confirm/cache/qss_abc.npz', 'npz')
    put(f'{A2}/a3_confirm/cache/.qss_x.123.tmp', 'tmp')
    for i in range(n_done):
        put(f'{A2}/a3_confirm/jobs/a3s3_x{i}_s150{i}_{i:012x}/result.json', {'job': f'{i:012x}'})
        put(f'{A2}/a3_confirm/jobs/a3s3_x{i}_s150{i}_{i:012x}/policy_10k.pt', 'weights')
    for i in range(n_partial):
        put(f'{A2}/a3_confirm/jobs/a3s3_xp{i}_s160{i}_{100 + i:012x}/job.log', 'killed')
    for rel in bundle.INPUTS + bundle.FROZEN:
        put(rel)
    fin = f'{A2}/a2_finalize'
    for rel in bundle.FINALIZE_LISTS:
        root_name = 'r6b' if rel.split('/')[0] == 'r6b_local' else rel.split('/')[0]
        s = {'group': 'g', 'name': rel.split('/')[0], 'seed': 1, 'job_id': f'{abs(hash(rel)) % 10**12:012d}'}
        put(f'{fin}/{rel}', {'jobs': [s]})
        put(f"{fin}/{root_name}/jobs/{bundle.job_dir_name(s)}/result.json", {'job': s['job_id']})
    for name in bundle.S5_OLD:
        s = {'group': 'a3s5', 'name': 'native', 'seed': 900, 'job_id': '0' * 11 + name[-1]}
        put(f'{A2}/{name}/manifest.json')
        put(f'{A2}/{name}/lists/s5_final.json', {'jobs': [s]})
        put(f'{A2}/{name}/jobs/{bundle.job_dir_name(s)}/result.json', {'job': s['job_id']})
        put(f'{A2}/{name}/jobs/a3s5c_y_s901_{"1" * 12}/job.log', 'curve job: only its name is kept')
    put(f'{A2}/a3_fix/jobs/g_x_s1000_{"2" * 12}/result.json', {'job': '2' * 12})
    return root


def test_bundle_round_trip_pack_unpack_verify_delta_merge(tmp_path):
    mac, pc = make_repo(tmp_path / 'mac'), tmp_path / 'pc'
    ocd = tmp_path / 'ocd'
    (ocd / 'results/Catalunya').mkdir(parents=True)
    for rel in bundle.OCD_EXTRA:
        (ocd / rel).write_text('track')
    zp = tmp_path / 'b.zip'

    def _main(*argv):
        old = sys.argv
        sys.argv = ['a3_confirm_bundle.py', *argv]
        try:
            bundle.main()
        finally:
            sys.argv = old
    _main('pack', '--repo', str(mac), '--out', str(zp), '--ocd', str(ocd), '--force')
    side = Path(str(zp) + '.sha256').read_text().split()[0]
    assert side == bundle.sha256_file(zp) and Path(str(zp) + '.manifest.txt').exists()
    with zipfile.ZipFile(zp) as z:
        man = json.loads(z.read(bundle.MANIFEST))
        names = set(z.namelist())
    files = man['files']
    A2 = 'runs/a2_pilot'
    # finished jobs of the run root yes, killed ones and policies no; both finished-job sets are counted
    assert sum(k.endswith('/result.json') and '/a3_confirm/jobs/' in k for k in files) == 3
    assert not any('policy_10k.pt' in k or 'job.log' in k for k in files)
    assert not any(k.endswith('.tmp') for k in files)
    assert f'{A2}/a3_confirm/state/turbo_r5/method_b2_told.pkl' in files and f'{A2}/a3_confirm/cache/qss_abc.npz' in files
    # the guard sees the other roots' job directories (names only); the run's own root is skipped
    assert any(d.startswith(f'{A2}/a3_fix/jobs/g_x_s1000_') for d in man['empty_dirs'])
    assert any('a3s5c_y_s901' in d for d in man['empty_dirs']) and not any('/a3_confirm/jobs/' in d for d in man['empty_dirs'])
    assert all(n.endswith('/') for n in names if n.startswith(f'{A2}/a3_fix/jobs/'))
    assert set(man['extras']) == {f'extras/ocd_first_lap/{r}' for r in bundle.OCD_EXTRA}
    # PC: unpack -> verify
    pc_ocd = tmp_path / 'pc_ocd'
    _main('unpack', str(zp), '--into', str(pc), '--ocd-dir', str(pc_ocd))
    assert (pc_ocd / bundle.OCD_EXTRA[0]).read_text() == 'track'
    _main('verify', '--repo', str(pc))
    from rlsetup.a3 import search
    assert search.used_job_seeds(pc / A2, skip_prefixes=('a3_confirm',)) == search.used_job_seeds(mac / A2, skip_prefixes=('a3_confirm',))
    _main('unpack', str(zp), '--into', str(pc))                                       # again: nothing to do, no error
    victim = pc / A2 / 'a3_fix/protocol.json'
    victim.write_text('{"tampered": 1}')
    with pytest.raises(SystemExit, match='changed'):
        _main('verify', '--repo', str(pc))
    with pytest.raises(SystemExit, match='other content'):
        _main('unpack', str(zp), '--into', str(pc))
    _main('unpack', str(zp), '--into', str(pc), '--force')
    _main('verify', '--repo', str(pc), '--all')
    bad = tmp_path / 'bad.zip'
    bad.write_bytes(zp.read_bytes()[:-9] + b'garbage!!')
    with pytest.raises(SystemExit, match='sha256'):
        _main('unpack', str(bad), '--into', str(tmp_path / 'pc2'), '--sha256', side)
    # the PC runs: a state change, new jobs, a re-driven killed job
    cj = pc / A2 / 'a3_confirm'
    (cj / 'state/turbo_r5/run.json').write_text('{"x": 2}')
    (cj / f'jobs/a3s3_xn_s1700_{"5" * 12}').mkdir(parents=True)
    (cj / f'jobs/a3s3_xn_s1700_{"5" * 12}/result.json').write_text(json.dumps({'job': '5' * 12}))
    (cj / f'jobs/a3s3_xn_s1700_{"5" * 12}/policy_10k.pt').write_text('w')
    (cj / f'jobs/a3s3_xp0_s1600_{100:012x}').mkdir(parents=True)
    (cj / f'jobs/a3s3_xp0_s1600_{100:012x}/result.json').write_text(json.dumps({'job': f'{100:012x}'}))
    (pc / A2 / 'a3_confirm_pc.log').write_text('chain log')
    dz = tmp_path / 'delta.zip'
    _main('delta', '--repo', str(pc), '--out', str(dz), '--light')
    with zipfile.ZipFile(dz) as z:
        d = json.loads(z.read(bundle.MANIFEST))
    assert set(d['files']) == {f'{A2}/a3_confirm/state/turbo_r5/run.json', f'{A2}/a3_confirm_pc.log',
                               f'{A2}/a3_confirm/jobs/a3s3_xn_s1700_{"5" * 12}/result.json',
                               f'{A2}/a3_confirm/jobs/a3s3_xp0_s1600_{100:012x}/result.json'}   # --light: no policy_10k.pt
    _main('merge', str(dz), '--into', str(mac))
    assert json.loads((mac / A2 / 'a3_confirm/state/turbo_r5/run.json').read_text()) == {'x': 2}
    assert (mac / A2 / f'a3_confirm/jobs/a3s3_xp0_s1600_{100:012x}/result.json').exists()
    # a finished job on the Mac is never overwritten by a different result
    (pc / A2 / 'a3_confirm/jobs' / f'a3s3_x0_s1500_{0:012x}' / 'result.json').write_text(json.dumps({'job': f'{0:012x}', 'x': 1}))
    _main('delta', '--repo', str(pc), '--out', str(dz), '--light')
    with pytest.raises(SystemExit, match='finished job'):
        _main('merge', str(dz), '--into', str(mac))


def test_unpack_does_not_need_rlsetup():
    src = (REPO / 'scripts/a3_confirm_bundle.py').read_text()
    assert not re.search(r'^\s*(import|from)\s+(rlsetup|numpy|torch)\b', src, re.M)       # runs on any Python on the PC


# --- the PowerShell chain keeps the bash chain's steps ----------------------------------------------------------------------
def steps(text, pat):
    out = []
    for line in text.splitlines():
        m = re.search(pat, line)
        if m and ' check ' not in m.group(1) and 'platform_check' not in m.group(1):   # -CheckOnly / -PlatformCheck: not chain steps
            out.append(re.sub(r'\s+', ' ', m.group(1)).replace('\\', '/'))
    return out


CHAIN = ['scripts/a3_search.py run --confirm PROCS', 'scripts/a3_search.py status --confirm', 'scripts/a3_s5.py plan --confirm',
         'scripts/a3_s5.py run --confirm PROCS', 'scripts/a3_s5.py analyse --confirm', 'scripts/a3_confirm_compare.py']


def test_powershell_chain_has_the_steps_of_the_bash_chain():
    ptxt = (REPO / 'platforms/windows/a3_confirm_chain.ps1').read_text()
    assert ptxt.isascii()                                                                  # Windows PowerShell 5.1 reads ANSI
    p = [re.sub(r' --procs \$Procs --procs-max \$Procs', ' PROCS', x) for x in steps(ptxt, r'^\s*Step\s+(scripts\\\S+.*)$')]
    assert p == CHAIN, p
    sh = REPO / 'runs/a2_pilot/a3_confirm_chain.sh'                                        # untracked (runs/): only where it exists
    if sh.exists():
        s = [re.sub(r' --procs \d+ --procs-max \d+', ' PROCS', x) for x in steps(sh.read_text(), r'^\$PY (scripts/\S+.*)$')]
        assert s == CHAIN, s
    for needle in ('Set-KeepAwake', 'A2_OCD_F1_WORKTREE', 'PYTHONUTF8', 'a3_confirm_chain.lock', 'Add-Content', 'ee8668398d81711a4d529ff169b252989cdd9b7f'):
        assert needle in ptxt, needle
    assert 'Add-Content' in ptxt and 'Set-Content -LiteralPath $LogPath' not in ptxt         # the log is appended to, never rewritten
    stop = (REPO / 'platforms/windows/stop_a3_confirm.ps1').read_text()
    assert stop.isascii() and 'a3_confirm_chain' in stop and 'a2_pilot' in stop
