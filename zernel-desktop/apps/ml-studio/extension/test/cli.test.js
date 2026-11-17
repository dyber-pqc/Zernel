// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const cli = require('../src/cli');

const RUN = {
    id: 'exp-20261110-120000-abcd1234',
    name: 'train',
    state: 'done',
    script: 'train.py',
    git_commit: 'abc1234',
    created_at: '2026-11-10T12:00:00Z',
    finished_at: '2026-11-10T12:00:12Z',
    duration_secs: 12.3,
    metrics: { loss: 0.2, step: 5 },
    hyperparams: { lr: 0.01, amp: true, 'api-key': '(hidden)' },
};

test('the list of runs is read as zernel prints it', () => {
    const runs = cli.parseList(JSON.stringify({ schema: 1, runs: [RUN] }));
    assert.equal(runs.length, 1);
    // A zernel from before notes, tags and the looks at the machine says
    // nothing of them, which reads as none.
    assert.deepEqual(runs[0], { ...RUN, note: null, tags: [], usage: null, machine: null });
});

test('an empty list is a list', () => {
    assert.deepEqual(cli.parseList('{"schema":1,"runs":[]}'), []);
});

test('fields that are missing or of the wrong kind do not break a run', () => {
    const [run] = cli.parseList(
        JSON.stringify({ schema: 1, runs: [{ id: 'exp-1', metrics: { loss: 'high', acc: 0.5 }, duration_secs: 'long' }] }),
    );
    assert.equal(run.name, 'exp-1');
    assert.equal(run.state, 'unknown');
    assert.equal(run.script, null);
    assert.equal(run.duration_secs, null);
    assert.deepEqual(run.metrics, { acc: 0.5 });
    assert.deepEqual(run.hyperparams, {});
});

test('fields a newer zernel adds are ignored', () => {
    const [run] = cli.parseList(JSON.stringify({ schema: 1, added: true, runs: [{ ...RUN, host: 'gpu-box' }] }));
    assert.equal(run.id, RUN.id);
    assert.equal(/** @type {any} */ (run).host, undefined);
});

test('an answer that is not the documented shape is refused', () => {
    /** @type {[string, RegExp][]} */
    const cases = [
        ['No experiments yet.', /did not answer with JSON/],
        ['[]', /unexpected/],
        ['{"runs":[]}', /no schema number/],
        ['{"schema":1}', /no list of runs/],
        ['{"schema":1,"runs":[{"name":"x"}]}', /no id/],
    ];
    for (const [text, message] of cases) {
        assert.throws(
            () => cli.parseList(text),
            (/** @type {any} */ error) => error instanceof cli.CliError && error.kind === 'format' && message.test(error.message),
            text,
        );
    }
});

test('a newer format than this version reads is refused, not guessed at', () => {
    assert.throws(
        () => cli.parseList('{"schema":2,"runs":[]}'),
        (/** @type {any} */ error) => error.kind === 'format' && /newer format/.test(error.message),
    );
});

test('the detail of a run carries its history and log', () => {
    const detail = cli.parseShow(
        JSON.stringify({
            schema: 1,
            run: RUN,
            log_path: '/home/u/.zernel/experiments/exp-1/output.log',
            series_total: 500,
            series: [
                { t: 0.1, values: { loss: 1.0, step: 1 } },
                { t: 0.2, values: { loss: 0.5, step: 2, bad: null } },
                { values: { loss: 0.4 } },
                'nonsense',
            ],
        }),
    );
    assert.equal(detail.run.id, RUN.id);
    assert.equal(detail.logPath, '/home/u/.zernel/experiments/exp-1/output.log');
    assert.equal(detail.seriesTotal, 500);
    assert.deepEqual(detail.series, [
        { t: 0.1, values: { loss: 1.0, step: 1 } },
        { t: 0.2, values: { loss: 0.5, step: 2 } },
    ]);
});

test('a run without log or history says so', () => {
    const detail = cli.parseShow(JSON.stringify({ schema: 1, run: RUN, log_path: null, series_total: 0, series: [] }));
    assert.equal(detail.logPath, null);
    assert.deepEqual(detail.series, []);
});

test('the list of models is read as zernel prints it', () => {
    const models = cli.parseModels(
        JSON.stringify({
            schema: 1,
            models: [
                {
                    name: 'resnet',
                    tag: 'v1',
                    version: '1.0.0',
                    size_bytes: 2048,
                    saved_at: '2026-11-10T12:00:00+00:00',
                    git_commit: null,
                    source_path: './ckpt',
                    path: '/home/u/.zernel/models/resnet/v1',
                },
                { tag: 'no-name' },
            ],
        }),
    );
    assert.deepEqual(models, [
        {
            name: 'resnet',
            tag: 'v1',
            version: '1.0.0',
            sizeBytes: 2048,
            savedAt: '2026-11-10T12:00:00+00:00',
            gitCommit: null,
            path: '/home/u/.zernel/models/resnet/v1',
            // A zernel from before models were signed says nothing of either.
            signature: null,
            runId: null,
        },
    ]);
});

test('a command that is not there is told apart from one that failed', async () => {
    await assert.rejects(
        cli.run('zernel-that-does-not-exist-anywhere', ['exp', 'list', '--json']),
        (/** @type {any} */ error) => error instanceof cli.CliError && error.kind === 'missing',
    );
});

test('a zernel without JSON output is called old, not broken', () => {
    const error = cli.explain(
        'zernel',
        ['exp', 'list', '--json'],
        /** @type {any} */ ({ code: 2 }),
        "error: unexpected argument '--json' found\n\nUsage: zernel exp list [OPTIONS]\n",
    );
    assert.equal(error.kind, 'old');
});

test('the reason zernel gives for a failure is passed on', () => {
    const error = cli.explain('zernel', ['exp', 'delete', 'exp-1'], /** @type {any} */ ({ code: 1 }), 'Error: experiment not found: exp-1\n');
    assert.equal(error.kind, 'failed');
    assert.equal(error.message, 'experiment not found: exp-1');
});

test('zernel is run without a shell, so an id cannot become a command', async () => {
    // Node itself stands in for zernel: it prints its arguments back.
    const out = await cli.run(process.execPath, ['-e', 'console.log(JSON.stringify(process.argv.slice(1)))', '--', '$(touch x); `id` && echo']);
    assert.deepEqual(JSON.parse(out), ['$(touch x); `id` && echo']);
});
