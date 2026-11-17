// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const cli = require('../src/cli');
const page = require('../src/page');
const { describe, account } = require('../src/machineWords');

const CHECKED = {
    at: '2026-11-17T10:00:00Z',
    reachable: true,
    kex: 'mlkem768x25519-sha256',
    host_key: 'ssh-ed25519 SHA256:Qm9vZ3VzIGZpbmdlcnByaW50IGZvciB0ZXN0cw',
    system: 'Linux x86_64',
    os: 'Debian GNU/Linux 13 (trixie)',
    python_version: '3.13.5',
    python_missing: false,
    rsync: true,
    cpus: 32,
    memory_mib: 257672,
    gpus: ['NVIDIA A100-SXM4-80GB, 81920 MiB', 'NVIDIA A100-SXM4-80GB, 81920 MiB'],
};

const LIST = JSON.stringify({
    schema: 1,
    config: '/home/ada/.ssh/config',
    machines: [
        {
            name: 'gpu',
            host: '10.0.0.5',
            user: 'ada',
            port: 2222,
            address: 'ada@10.0.0.5:2222',
            python: 'python3',
            checked: CHECKED,
            kex_label: 'ML-KEM-768 with X25519, post-quantum',
            post_quantum: true,
        },
        { name: 'old-box', host: 'old', port: 22, address: 'old', python: 'python3', checked: null, kex_label: null, post_quantum: null },
        { name: '-oProxyCommand=x', address: 'x', python: 'python3', checked: null },
        'not a machine',
    ],
});

test('machines are read from zernel machine list, and only plain names are kept', () => {
    const machines = cli.parseMachines(LIST);
    assert.deepEqual(
        machines.map((m) => m.name),
        ['gpu', 'old-box'],
    );
    const gpu = machines[0];
    assert.equal(gpu.address, 'ada@10.0.0.5:2222');
    assert.equal(gpu.postQuantum, true);
    assert.equal(gpu.kexLabel, 'ML-KEM-768 with X25519, post-quantum');
    assert.equal(gpu.checked?.os, 'Debian GNU/Linux 13 (trixie)');
    assert.equal(gpu.checked?.gpus.length, 2);
    assert.equal(gpu.checked?.memoryMib, 257672);
    assert.equal(machines[1].checked, null);
    assert.throws(() => cli.parseMachines('{"schema":1}'), /no list of machines/);
    assert.throws(() => cli.parseMachines('{"schema":9,"machines":[]}'), /newer format/);
});

test('a machine is described by what its last check found', () => {
    const [gpu, old] = cli.parseMachines(LIST);
    assert.equal(describe(gpu), 'ada@10.0.0.5:2222 · post-quantum · 2 GPUs');
    assert.equal(describe(old), 'old · not checked yet');
    const classical = { ...gpu, postQuantum: false, checked: { ...gpu.checked, gpus: [] } };
    assert.equal(describe(/** @type {any} */ (classical)), 'ada@10.0.0.5:2222 · not post-quantum');
    const unknown = { ...gpu, checked: { ...gpu.checked, reachable: false, problem: 'ssh does not know the host key', problemCode: 'unknown-host-key' } };
    assert.equal(describe(/** @type {any} */ (unknown)), 'ada@10.0.0.5:2222 · host key not trusted yet');
    const changed = { ...gpu, checked: { ...gpu.checked, reachable: false, problem: 'x', problemCode: 'changed-host-key' } };
    assert.equal(describe(/** @type {any} */ (changed)), 'ada@10.0.0.5:2222 · host key changed');
    const away = { ...gpu, checked: { ...gpu.checked, reachable: false, problem: 'x', problemCode: 'unreachable' } };
    assert.equal(describe(/** @type {any} */ (away)), 'ada@10.0.0.5:2222 · not usable');

    const text = account(gpu);
    assert.match(text, /Key exchange: ML-KEM-768 with X25519, post-quantum/);
    assert.match(text, /Host key: ssh-ed25519 SHA256:/);
    assert.match(text, /Runs start with python3 \(Python 3\.13\.5\)/);
    assert.match(text, /only what changed/);
    assert.match(account(old), /Not checked yet/);
    for (const words of [describe(gpu), account(gpu), account(old), describe(/** @type {any} */ (unknown))]) {
        assert.ok(!/[–—→]/.test(words), words);
    }
});

test('the check of one machine and the host key it offers are read', () => {
    const machine = cli.parseMachineCheck(JSON.stringify({ schema: 1, machine: JSON.parse(LIST).machines[0] }));
    assert.equal(machine.name, 'gpu');
    const key = cli.parseHostKey(
        JSON.stringify({
            schema: 1,
            host_key: { name: 'gpu', address: 'ada@10.0.0.5:2222', known: false, key: { fingerprint: 'SHA256:Qm9vZ3VzIGZpbmdlcnByaW50IGZvciB0ZXN0cw', kind: 'ED25519' } },
        }),
    );
    assert.deepEqual(key, { name: 'gpu', address: 'ada@10.0.0.5:2222', known: false, fingerprint: 'SHA256:Qm9vZ3VzIGZpbmdlcnByaW50IGZvciB0ZXN0cw', kind: 'ED25519' });
    assert.throws(() => cli.parseHostKey(JSON.stringify({ schema: 1, host_key: { name: 'gpu', key: { fingerprint: 'MD5:aa:bb' } } })), /no fingerprint/);
});

test('what is typed for a new machine is checked before zernel sees it', () => {
    assert.equal(cli.machineProblem({ name: 'gpu', host: '10.0.0.5', user: 'ada', port: 22 }), null);
    assert.equal(cli.machineProblem({ name: 'gpu.lab', host: 'gpu.example.org' }), null);
    assert.match(String(cli.machineProblem({ name: '-oProxyCommand=x', host: 'h' })), /machine name/);
    assert.match(String(cli.machineProblem({ name: 'gpu', host: 'h; reboot' })), /host/);
    assert.match(String(cli.machineProblem({ name: 'gpu', host: 'h', user: 'a b' })), /user name/);
    assert.match(String(cli.machineProblem({ name: 'gpu', host: 'h', port: 0 })), /port/);
    assert.match(String(cli.machineProblem({ name: 'gpu', host: 'h', port: 70000 })), /port/);
});

test('a run goes to a machine by name only, and a fetch only for a path inside the folder', () => {
    assert.deepEqual(cli.runArgs(null, 'train.py', ['--lr', '0.1']), ['run', 'train.py', '--lr', '0.1']);
    assert.deepEqual(cli.runArgs('gpu', 'train.py', ['--lr', '0.1']), ['run', '--on', 'gpu', 'train.py', '--lr', '0.1']);
    assert.throws(() => cli.runArgs('-oProxyCommand=x', 'train.py', []));
    assert.deepEqual(cli.fetchArgs('exp-20261117-100000-abcd1234', 'models/model.pt'), ['exp', 'fetch', 'exp-20261117-100000-abcd1234', 'models/model.pt']);
    for (const bad of ['../x', '/etc/passwd', 'a/../../b', './x', '', 'a//b']) {
        assert.throws(() => cli.fetchArgs('exp-20261117-100000-abcd1234', bad), /Not a file of a run/, bad);
    }
    assert.throws(() => cli.fetchArgs('not-a-run', 'x.pt'));
});

/**
 * A run on a machine, as zernel exp show --json gives it.
 * @param {string} state
 * @param {unknown} outputs
 */
function remoteShow(state, outputs) {
    return JSON.stringify({
        schema: 1,
        run: {
            id: 'exp-20261117-100000-abcd1234',
            name: 'train',
            state,
            script: 'train.py',
            git_commit: null,
            created_at: '2026-11-17T10:00:00Z',
            finished_at: state === 'done' ? '2026-11-17T10:05:00Z' : null,
            duration_secs: state === 'done' ? 300 : null,
            metrics: { loss: 0.1 },
            hyperparams: {},
            note: null,
            tags: [],
            usage: null,
            machine: {
                name: 'gpu',
                address: 'ada@10.0.0.5:2222',
                folder: '/home/ada/zernel-runs/digits-1a2b3c4d',
                kex: 'mlkem768x25519-sha256',
                kex_label: 'ML-KEM-768 with X25519, post-quantum',
                post_quantum: true,
            },
        },
        log_path: null,
        log_tail: [],
        series_total: 0,
        series: [],
        cwd: '/home/ada/zernel-projects/digits',
        script_sha256: null,
        outputs,
        usage_series: [],
    });
}

test('the page of a run on a machine names it, and offers to fetch what is only there', () => {
    const detail = cli.parseShow(
        remoteShow('done', {
            schema: 1,
            truncated: false,
            machine: 'gpu',
            files: [
                { path: 'models/model.pt', size_bytes: 5632, written_at: '2026-11-17T10:04:00Z', checkpoint: true, here: false },
                { path: 'models/best.pt', size_bytes: 5632, written_at: '2026-11-17T10:04:30Z', checkpoint: true, here: true },
                { path: 'log.txt', size_bytes: 10, written_at: '2026-11-17T10:04:00Z', checkpoint: false, here: false },
            ],
        }),
    );
    assert.equal(detail.run.machine?.name, 'gpu');
    assert.equal(detail.outputs?.machine, 'gpu');
    const content = page.runPage(detail);
    const facts = Object.fromEntries(content.heads[0].facts);
    assert.equal(facts['Ran on'], 'gpu (ada@10.0.0.5:2222)');
    assert.equal(facts['Key exchange'], 'ML-KEM-768 with X25519, post-quantum');
    assert.equal(content.heads[0].canFollow, false);
    assert.equal(content.files?.title, 'Files it wrote on gpu');
    const rows = Object.fromEntries((content.files?.rows ?? []).map((row) => [row.path, row]));
    // Only here, a checkpoint can be saved as a model.
    assert.deepEqual([rows['models/model.pt'].canFetch, rows['models/model.pt'].canSave, rows['models/model.pt'].fetched], [true, false, false]);
    assert.deepEqual([rows['models/best.pt'].canFetch, rows['models/best.pt'].canSave, rows['models/best.pt'].fetched], [false, true, true]);
    assert.deepEqual([rows['log.txt'].canFetch, rows['log.txt'].canSave], [true, false]);
    assert.match(content.files?.note ?? '', /stay there/);
});

test('a run on a machine that nobody follows can be followed again', () => {
    const content = page.runPage(cli.parseShow(remoteShow('unfollowed', null)));
    assert.equal(content.heads[0].stateLabel, 'Not followed');
    assert.equal(content.heads[0].canFollow, true);
    assert.match(content.heads[0].followNote, /may well go on there/);
    assert.equal(content.live, false);
    assert.equal(content.files?.title, 'Files it wrote on gpu');
    assert.ok(!/[–—→]/.test(content.heads[0].followNote));
});

test('a run on this computer has no machine and no fetch', () => {
    const json = JSON.parse(remoteShow('done', { schema: 1, truncated: false, files: [{ path: 'm.pt', size_bytes: 1, written_at: '', checkpoint: true }] }));
    delete json.run.machine;
    const detail = cli.parseShow(JSON.stringify(json));
    assert.equal(detail.run.machine, null);
    assert.equal(detail.outputs?.machine, null);
    const content = page.runPage(detail);
    assert.equal(content.files?.title, 'Files it wrote');
    assert.deepEqual([content.files?.rows[0].canFetch, content.files?.rows[0].canSave, content.files?.rows[0].fetched], [false, true, false]);
    assert.ok(!content.heads[0].facts.some(([label]) => label === 'Ran on'));
});
