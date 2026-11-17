// Copyright (C) 2026 Dyber, Inc.
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const cli = require('../src/cli');
const page = require('../src/page');
const { DEFAULT_VIEW, runsTable, toView } = require('../src/runsTable');

const NOW = new Date('2026-11-12T12:00:00Z');

/**
 * A run as `zernel exp list --json` prints it.
 * @param {string} id
 * @param {Record<string, unknown>} [over]
 */
function raw(id, over = {}) {
    return {
        id: `exp-20261112-1000${id}-abcd1234`,
        name: 'train',
        state: 'done',
        script: 'train.py',
        git_commit: 'abc1234',
        created_at: `2026-11-12T10:00:${id}Z`,
        finished_at: `2026-11-12T10:01:${id}Z`,
        duration_secs: 60,
        metrics: {},
        hyperparams: {},
        note: null,
        tags: [],
        usage: null,
        machine: null,
        ...over,
    };
}

/** @param {Record<string, unknown>[]} runs */
function listed(runs) {
    return cli.parseList(JSON.stringify({ schema: 1, runs }));
}

const RUNS = listed([
    raw('40', {
        name: 'wide',
        metrics: { loss: 0.31, accuracy: 0.88, epoch: 30 },
        hyperparams: { lr: 0.1, hidden: 64 },
        tags: ['sweep'],
        usage: { schema: 1, samples: 20, cpu_mean: 380, cpu_peak: 400, rss_peak_mib: 2048, gpu: null },
    }),
    raw('30', {
        name: 'baseline',
        metrics: { loss: 0.1707, accuracy: 0.912, epoch: 30 },
        hyperparams: { lr: 0.02, hidden: 24 },
        tags: ['baseline', 'sweep'],
        note: 'The one to beat. Loss settles after epoch 12, and nothing is gained by going on any further.',
        usage: {
            schema: 1,
            samples: 7,
            cpu_mean: 187.4,
            cpu_peak: 240,
            rss_peak_mib: 812.3,
            gpu: { count: 1, util_mean: 93, util_peak: 99, mem_peak_mib: 10240, run_mem_peak_mib: 9800 },
        },
    }),
    raw('20', { name: 'crash', state: 'failed', duration_secs: 0.4, hyperparams: { lr: 5 } }),
    raw('10', { name: 'long', state: 'running', duration_secs: null, finished_at: null, metrics: { loss: 0.9 }, hyperparams: { lr: 0.001, hidden: 24 } }),
]);

/**
 * @param {Partial<import('../src/runsTable').View>} [change]
 */
function table(change = {}) {
    return runsTable(RUNS, { ...toView(DEFAULT_VIEW), ...change }, NOW);
}

/** @param {import('../src/runsTable').RunsTable} t */
function names(t) {
    return t.rows.map((row) => row.name);
}

/**
 * @param {import('../src/runsTable').RunsTable} t
 * @param {string} key
 */
function column(t, key) {
    const index = t.columns.findIndex((c) => c.key === key);
    assert.notEqual(index, -1, `the column ${key} is shown`);
    return t.rows.map((row) => row.cells[index].text);
}

test('the usual columns are what tells runs apart, the newest run first', () => {
    const t = table();
    assert.deepEqual(names(t), ['wide', 'baseline', 'crash', 'long']);
    assert.deepEqual(
        t.columns.map((c) => c.key),
        // Results and settings that the most runs have. The epoch counts how far a run is and is not a result.
        ['state', 'name', 'tags', 'started', 'duration', 'metric:loss', 'metric:accuracy', 'setting:lr', 'setting:hidden', 'use:memory', 'use:gpu', 'note'],
    );
    assert.equal(t.columns.find((c) => c.key === 'started')?.sorted, 'descending');
    assert.equal(t.summary, '4 runs');
    assert.equal(t.live, true);
    assert.deepEqual(t.tags, ['baseline', 'sweep']);
    assert.deepEqual(column(t, 'metric:loss'), ['0.31', '0.1707', '', '0.9']);
    assert.deepEqual(column(t, 'setting:lr'), ['0.1', '0.02', '5', '0.001']);
    assert.deepEqual(column(t, 'use:memory'), ['2.0 GiB', '812 MiB', '', '']);
    assert.deepEqual(column(t, 'use:gpu'), ['', '93%', '', '']);
    assert.deepEqual(column(t, 'state'), ['Done', 'Done', 'Failed', 'Running']);
    // A run that is still going: for how long by now, ten seconds short of two hours.
    assert.equal(column(t, 'duration')[3], '1 h 59 min');
});

test('a column orders the table, and a run without a value there comes last either way', () => {
    const up = table({ sort: { key: 'metric:loss', descending: false } });
    assert.deepEqual(names(up), ['baseline', 'wide', 'long', 'crash']);
    assert.equal(up.columns.find((c) => c.key === 'metric:loss')?.sorted, 'ascending');
    const down = table({ sort: { key: 'metric:loss', descending: true } });
    assert.deepEqual(names(down), ['long', 'wide', 'baseline', 'crash']);

    // Settings that are numbers are ordered as numbers, not as text.
    assert.deepEqual(names(table({ sort: { key: 'setting:lr', descending: false } })), ['long', 'baseline', 'wide', 'crash']);
    assert.deepEqual(names(table({ sort: { key: 'name', descending: false } })), ['baseline', 'crash', 'long', 'wide']);
    assert.deepEqual(names(table({ sort: { key: 'use:memory', descending: true } })), ['wide', 'baseline', 'crash', 'long']);
    // A column that is not there orders by the start, as at first.
    assert.deepEqual(names(table({ sort: { key: 'metric:gone', descending: true } })), ['wide', 'baseline', 'crash', 'long']);
});

test('the filter looks in names, tags, notes, states and settings, and the tag choice narrows further', () => {
    assert.deepEqual(names(table({ filter: 'BASE' })), ['baseline']);
    assert.deepEqual(names(table({ filter: 'failed' })), ['crash']);
    assert.deepEqual(names(table({ filter: 'to beat' })), ['baseline']);
    assert.deepEqual(names(table({ filter: 'hidden=24' })), ['baseline', 'long']);
    assert.deepEqual(names(table({ filter: 'hidden=24 running' })), ['long']);
    assert.deepEqual(names(table({ tag: 'sweep' })), ['wide', 'baseline']);
    assert.deepEqual(names(table({ tag: 'sweep', filter: 'wide' })), ['wide']);
    // A tag no run has any more does not empty the table.
    assert.equal(table({ tag: 'gone' }).rows.length, 4);

    const none = table({ filter: 'nothing like this' });
    assert.equal(none.rows.length, 0);
    assert.equal(none.summary, '0 of 4 runs');
    assert.match(none.empty, /No run matches/);
    assert.match(runsTable([], toView(DEFAULT_VIEW), NOW).empty, /No runs yet/);
});

test('the columns are the ones chosen, and the name always stays', () => {
    const t = table({ columns: ['metric:accuracy', 'id', 'use:cpu', 'gone'] });
    assert.deepEqual(
        t.columns.map((c) => c.key),
        ['name', 'metric:accuracy', 'use:cpu', 'id'],
    );
    assert.deepEqual(column(t, 'use:cpu'), ['380%', '187%', '', '']);
    const offered = t.choices.map((c) => c.key);
    for (const key of ['state', 'note', 'script', 'commit', 'metric:epoch', 'setting:hidden', 'use:gpumem']) {
        assert.ok(offered.includes(key), key);
    }
    assert.equal(t.choices.find((c) => c.key === 'metric:accuracy')?.shown, true);
    assert.equal(t.choices.find((c) => c.key === 'state')?.shown, false);
    assert.deepEqual([...new Set(t.choices.map((c) => c.group))].sort(), ['Machine', 'Results', 'Run', 'Settings']);
});

test('a long note is cut in its cell and whole in its title', () => {
    const t = table({ columns: ['name', 'note'] });
    const cell = t.rows[1].cells[1];
    assert.equal(cell.text.length, 80);
    assert.ok(cell.text.endsWith('...'));
    assert.match(cell.title ?? '', /nothing is gained by going on any further\.$/);
    assert.equal(t.rows[0].cells[1].text, '');
});

test('what a page kept is made whole before it is used', () => {
    assert.deepEqual(toView(null), { filter: '', tag: null, sort: { key: 'started', descending: true }, columns: null });
    assert.deepEqual(toView({ filter: 7, tag: '', sort: 'loss', columns: 'all' }), toView(null));
    assert.deepEqual(toView({ filter: 'lr', tag: 'sweep', sort: { key: 'metric:loss', descending: false }, columns: ['name', 3, 'id'] }), {
        filter: 'lr',
        tag: 'sweep',
        sort: { key: 'metric:loss', descending: false },
        columns: ['name', 'id'],
    });
});

test('the table says nothing about which run is better', () => {
    const all = JSON.stringify(table());
    assert.ok(!/best|better|worse|winner|improv/i.test(all), all);
    assert.ok(!/[‒-―←-⇿]/.test(all));
});

// ------------------------------------------------- the page of one run

/**
 * What `zernel exp show --json` prints.
 * @param {Record<string, unknown>} run
 * @param {Record<string, unknown>} [over]
 */
function shown(run, over = {}) {
    return cli.parseShow(JSON.stringify({ schema: 1, run, log_path: null, log_tail: [], series_total: 0, series: [], ...over }));
}

const BASELINE = raw('30', {
    name: 'baseline',
    tags: ['baseline', 'sweep'],
    note: 'The one to beat.',
    usage: { schema: 1, samples: 3, cpu_mean: 187.4, cpu_peak: 240, rss_peak_mib: 812.3, gpu: { count: 2, util_mean: 93, util_peak: 99, mem_peak_mib: 10240, run_mem_peak_mib: 9800 } },
});

test('the page of a run shows its tags and note, what it used and what it wrote', () => {
    const detail = shown(BASELINE, {
        cwd: '/home/ada/zernel-projects/first',
        script_sha256: 'ab'.repeat(32),
        outputs: {
            schema: 1,
            truncated: false,
            files: [
                { path: 'models/starter.pt', size_bytes: 5632, written_at: '2026-11-12T10:00:50Z', checkpoint: true },
                { path: 'log.csv', size_bytes: 90, written_at: '2026-11-12T10:00:40Z', checkpoint: false },
                { path: '../outside.pt', size_bytes: 1, written_at: '2026-11-12T10:00:40Z', checkpoint: true },
            ],
        },
        usage_series: [
            { t: 1, cpu: 100, rss_mib: 400, gpus: [{ index: 0, util: 90, mem_mib: 5000, mem_total_mib: 24564 }, { index: 1, util: 70, mem_mib: 100, mem_total_mib: 24564 }], gpu_mem_run_mib: 4900 },
            { t: 3, rss_mib: 800, gpus: [{ index: 0, util: 100, mem_mib: 9900, mem_total_mib: 24564 }], gpu_mem_run_mib: 9800 },
            { t: 5, cpu: 240, rss_mib: 812.3 },
        ],
    });
    const content = page.runPage(detail, NOW);
    assert.deepEqual(content.said, { tags: ['baseline', 'sweep'], note: 'The one to beat.' });

    assert.deepEqual(
        content.files?.rows.map((row) => [row.path, row.checkpoint, row.canSave]),
        // A path that leads out of the folder of the run is not taken from zernel's answer.
        [
            ['models/starter.pt', true, true],
            ['log.csv', false, false],
        ],
    );
    assert.equal(content.files?.rows[0].size, '6 KiB');
    assert.match(content.files?.note ?? '', /another program wrote there in that time is listed too/);

    assert.deepEqual(content.use?.facts, [
        ['Memory at most', '812 MiB'],
        ['Processor, mean', '187% of one core'],
        ['Processor at most', '240% of one core'],
        ['GPU busy, mean', '93% over 2 GPUs'],
        ['GPU memory of this run at most', '9.6 GiB'],
        ['GPU memory in use on the machine at most', '10.0 GiB'],
    ]);
    assert.deepEqual(
        content.use?.charts.map((chart) => [chart.name, chart.axis, chart.lines[0].length]),
        [
            // A look without a figure is a gap in the line, not a zero.
            ['use:cpu', 'time', 2],
            ['use:memory', 'time', 3],
            ['use:gpu', 'time', 2],
            ['use:gpumem', 'time', 2],
        ],
    );
    // How busy the GPUs were is the mean over them.
    assert.deepEqual(content.use?.charts[2].lines[0][0], [1, 80]);
    assert.match(content.use?.note ?? '', /^From 3 looks/);
    assert.ok(!/No NVIDIA GPU/.test(content.use?.note ?? ''));
});

test('a run that was not looked at, or wrote nothing, says so and shows no figures', () => {
    const finished = page.runPage(shown(raw('20', { state: 'failed' }), { outputs: { schema: 1, truncated: false, files: [] } }), NOW);
    assert.deepEqual(finished.use?.facts, []);
    assert.deepEqual(finished.use?.charts, []);
    assert.match(finished.use?.note ?? '', /no figures/);
    assert.deepEqual(finished.files?.rows, []);
    assert.match(finished.files?.note ?? '', /wrote no files/);
    assert.deepEqual(finished.said, { tags: [], note: '' });

    // A run from before lists were made says nothing about files at all.
    assert.equal(page.runPage(shown(raw('20')), NOW).files, null);

    const going = page.runPage(shown(raw('10', { state: 'running', duration_secs: null, finished_at: null })), NOW);
    assert.equal(going.use, null);
    assert.match(going.files?.note ?? '', /listed when it has ended/);
});

test('a machine without an NVIDIA GPU is said to have shown none, and a cut list says it was cut', () => {
    const detail = shown(raw('40', { usage: { schema: 1, samples: 1, cpu_mean: null, cpu_peak: null, rss_peak_mib: 40, gpu: null } }), {
        cwd: null,
        outputs: { schema: 1, truncated: true, files: [{ path: 'model.pt', size_bytes: 10, written_at: '2026-11-12T10:00:50Z', checkpoint: true }] },
        usage_series: [{ t: 1, rss_mib: 40 }],
    });
    const content = page.runPage(detail, NOW);
    assert.deepEqual(content.use?.facts, [['Memory at most', '40 MiB']]);
    assert.deepEqual(content.use?.charts, [], 'one look is a figure, not a course over time');
    assert.match(content.use?.note ?? '', /^From one look.*No NVIDIA GPU was seen while it ran\.$/);
    assert.match(content.files?.note ?? '', /not looked through to the end/);
    // Without the folder the run was started in, the file cannot be found to save it.
    assert.equal(content.files?.rows[0].canSave, false);
});

test('two runs set side by side have no tags, files or figures of one of them', () => {
    const a = shown(BASELINE);
    const b = shown(raw('40'));
    const content = page.comparePage(a, b, NOW);
    assert.equal(content.said, null);
    assert.equal(content.files, null);
    assert.equal(content.use, null);
});

test('tags that could not be given on a command line are not taken from an answer', () => {
    const [run] = listed([raw('30', { tags: ['fine', '--json', 'two words', 7, 'a'.repeat(33)] })]);
    assert.deepEqual(run.tags, ['fine']);
});
