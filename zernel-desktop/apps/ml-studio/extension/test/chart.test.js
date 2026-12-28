// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const chart = require('../media/chart.js');
const page = require('../src/page');

/**
 * @param {number} n
 * @param {(i: number) => Record<string, number>} values
 */
function history(n, values) {
    return Array.from({ length: n }, (_, i) => ({ t: i * 0.5, values: values(i) }));
}

test('ticks are round numbers that enclose the range', () => {
    assert.deepEqual(chart.niceTicks(0, 1, 5).ticks, [0, 0.2, 0.4, 0.6, 0.8, 1]);
    assert.deepEqual(chart.niceTicks(0.13, 0.87, 4).ticks, [0, 0.2, 0.4, 0.6, 0.8, 1]);
    assert.deepEqual(chart.niceTicks(0, 4180, 5).ticks, [0, 1000, 2000, 3000, 4000, 5000]);
    assert.deepEqual(chart.niceTicks(-3, 7, 5).ticks, [-4, -2, 0, 2, 4, 6, 8]);
});

test('ticks carry no floating point dust', () => {
    for (const tick of chart.niceTicks(0.1, 0.7, 6).ticks) {
        assert.ok(String(tick).length <= 4, String(tick));
    }
});

test('a flat line still gets a scale around it', () => {
    const { ticks } = chart.niceTicks(0.5, 0.5, 4);
    assert.ok(ticks[0] < 0.5 && ticks[ticks.length - 1] > 0.5);
    assert.ok(chart.niceTicks(0, 0, 4).ticks.length >= 2);
});

test('tick labels have the decimals their step needs and no more', () => {
    assert.equal(chart.tickLabel(0.2, 0.2), '0.2');
    assert.equal(chart.tickLabel(1, 0.2), '1.0');
    assert.equal(chart.tickLabel(2000, 1000), '2000');
    assert.equal(chart.tickLabel(0, 0.05), '0');
    assert.equal(chart.tickLabel(0.00003, 0.00001), '3.0e-5');
    assert.equal(chart.tickLabel(2500000, 500000), '2.5e6');
});

test('metrics are drawn in a fixed order, and step and epoch are not metrics', () => {
    const points = history(3, (i) => ({ step: i, epoch: 0, zeta: 1, accuracy: 0.5, loss: 1 }));
    assert.deepEqual(chart.metricNames([points]), ['loss', 'accuracy', 'zeta']);
    assert.deepEqual(chart.metricNames([[], []]), []);
});

test('a metric is drawn against steps only when every reading has one', () => {
    const withSteps = history(4, (i) => ({ step: i * 10, loss: 1 / (i + 1) }));
    const without = history(4, (i) => ({ loss: 1 / (i + 1) }));
    const mixed = [...withSteps, { t: 9, values: { loss: 0.1 } }];
    const backwards = history(4, (i) => ({ step: 10 - i, loss: 1 }));
    assert.equal(chart.axisFor([withSteps], 'loss'), 'step');
    assert.equal(chart.axisFor([without], 'loss'), 'time');
    assert.equal(chart.axisFor([mixed], 'loss'), 'time');
    assert.equal(chart.axisFor([backwards], 'loss'), 'time');
    assert.equal(chart.axisFor([withSteps, without], 'loss'), 'time');
    assert.equal(chart.axisFor([[]], 'loss'), 'time');
});

test('readings are taken out as pairs, skipping the ones without the metric', () => {
    /** @type {{t: number, values: Record<string, number>}[]} */
    const points = [
        { t: 1, values: { step: 10, loss: 0.9 } },
        { t: 2, values: { step: 20 } },
        { t: 3, values: { step: 30, loss: 0.7 } },
    ];
    assert.deepEqual(chart.extract(points, 'loss', 'step'), [
        [10, 0.9],
        [30, 0.7],
    ]);
    assert.deepEqual(chart.extract(points, 'loss', 'time'), [
        [1, 0.9],
        [3, 0.7],
    ]);
});

test('the layout puts every reading inside the plot', () => {
    const line = /** @type {[number, number][]} */ (Array.from({ length: 50 }, (_, i) => [i * 10, 1 / (i + 1)]));
    const at = chart.layout({ lines: [line], axis: 'step', width: 420, height: 190 });
    assert.equal(at.empty, false);
    assert.equal(at.xTitle, 'step');
    for (const [x, y] of line) {
        const px = at.scaleX(x);
        const py = at.scaleY(y);
        assert.ok(px >= at.plot.x0 - 0.01 && px <= at.plot.x1 + 0.01, `x ${px}`);
        assert.ok(py >= at.plot.y0 - 0.01 && py <= at.plot.y1 + 0.01, `y ${py}`);
    }
    assert.match(at.paths[0], /^M[\d.]+ [\d.]+(L[\d.]+ [\d.]+){49}$/);
    // The x axis ends where the run ends.
    assert.ok(Math.abs(at.scaleX(490) - at.plot.x1) < 0.01);
    assert.ok(Math.abs(at.invertX(at.scaleX(250)) - 250) < 1e-6);
    for (const tick of [...at.xTicks]) {
        assert.ok(tick.pos >= at.plot.x0 - 0.5 && tick.pos <= at.plot.x1 + 0.5);
    }
});

test('a time axis picks the unit that keeps its numbers small', () => {
    const short = chart.layout({ lines: [[[0, 1], [90, 2]]], axis: 'time', width: 400, height: 190 });
    const medium = chart.layout({ lines: [[[0, 1], [1800, 2]]], axis: 'time', width: 400, height: 190 });
    const long = chart.layout({ lines: [[[0, 1], [6 * 3600, 2]]], axis: 'time', width: 400, height: 190 });
    assert.equal(short.xTitle, 'time (s)');
    assert.equal(medium.xTitle, 'time (min)');
    assert.equal(long.xTitle, 'time (h)');
    assert.equal(medium.xTicks[medium.xTicks.length - 1].label, '30');
    assert.equal(long.xTicks[long.xTicks.length - 1].label, '6');
});

test('one reading is a dot, and no readings is an empty chart, not an error', () => {
    const one = chart.layout({ lines: [[[5, 0.4]]], axis: 'step', width: 400, height: 190 });
    assert.deepEqual(one.dots.map(Boolean), [true]);
    assert.ok(Number.isFinite(one.dots[0]?.x) && Number.isFinite(one.dots[0]?.y));
    const none = chart.layout({ lines: [[]], axis: 'step', width: 400, height: 190 });
    assert.equal(none.empty, true);
    assert.equal(none.paths[0], '');
});

test('steps are whole numbers on the axis', () => {
    const at = chart.layout({ lines: [[[1, 0.5], [2, 0.4], [3, 0.3]]], axis: 'step', width: 600, height: 190 });
    for (const tick of at.xTicks) {
        assert.match(tick.label, /^\d+$/);
    }
});

test('the reading nearest to a position is found', () => {
    /** @type {[number, number][]} */
    const line = [[0, 1], [10, 2], [20, 3], [30, 4]];
    assert.equal(chart.nearest(line, -5), 0);
    assert.equal(chart.nearest(line, 4), 0);
    assert.equal(chart.nearest(line, 6), 1);
    assert.equal(chart.nearest(line, 24), 2);
    assert.equal(chart.nearest(line, 99), 3);
    assert.equal(chart.nearest([], 1), -1);
    assert.equal(chart.nearest([[7, 1]], 100), 0);
});

// ----------------------------------------------------------- the page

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
    hyperparams: { lr: 0.01, name: 'run 7' },
    note: null,
    tags: [],
    usage: null,
    machine: null,
};

/** What a run from before zernel noted its folder, its files and its use of the machine has of those. */
const REST = { cwd: null, scriptSha256: null, outputs: null, usageSeries: [] };

test('the page of a run says what zernel recorded and nothing else', () => {
    const series = history(5, (i) => ({ step: i + 1, loss: 1 / (i + 1) }));
    const content = page.runPage({ ...REST, run: RUN, logPath: '/x/output.log', logTail: [], seriesTotal: 5, series });
    assert.equal(content.mode, 'run');
    assert.equal(content.title, 'train');
    assert.equal(content.live, false);
    assert.equal(content.heads[0].stateLabel, 'Done');
    assert.equal(content.heads[0].hasLog, true);
    assert.deepEqual(
        content.heads[0].facts.map(([label]) => label),
        ['Script', 'Started', 'Duration', 'Git commit'],
    );
    assert.equal(content.charts.length, 1);
    assert.equal(content.charts[0].name, 'loss');
    assert.equal(content.charts[0].axis, 'step');
    assert.deepEqual(content.charts[0].latest, ['0.2']);
    assert.deepEqual(content.metrics.rows.map((row) => row.cells), [
        ['loss', '0.2'],
        ['step', '5'],
    ]);
    assert.deepEqual(content.settings.rows.map((row) => row.cells), [
        ['lr', '0.01'],
        ['name', 'run 7'],
    ]);
    assert.deepEqual(content.notes, []);
});

test('a run that is still going says for how long, and is marked live', () => {
    const content = page.runPage(
        { ...REST, run: { ...RUN, state: 'running', duration_secs: null, finished_at: null }, logPath: null, logTail: [], seriesTotal: 0, series: [] },
        new Date('2026-11-10T12:02:05Z'),
    );
    assert.equal(content.live, true);
    assert.deepEqual(content.heads[0].facts.find(([label]) => label === 'Running for'), ['Running for', '2 min 5 s']);
    assert.equal(content.heads[0].hasLog, false);
});

test('a run with last values and no history says that the history is missing', () => {
    const content = page.runPage({ ...REST, run: RUN, logPath: null, logTail: [], seriesTotal: 0, series: [] });
    assert.equal(content.charts.length, 0);
    assert.match(content.chartsEmpty, /No history was kept/);
});

test('a run that printed no metrics is told what zernel looks for', () => {
    const content = page.runPage({ ...REST, run: { ...RUN, metrics: {}, hyperparams: {} }, logPath: null, logTail: [], seriesTotal: 0, series: [] });
    assert.match(content.chartsEmpty, /loss: 0\.42/);
    assert.match(content.metrics.empty, /no metrics/);
    assert.match(content.settings.empty, /without named arguments/);
});

test('thinned charts say how much of the history they show', () => {
    const series = history(1500, (i) => ({ loss: 1 / (i + 1) }));
    const content = page.runPage({ ...REST, run: RUN, logPath: null, logTail: [], seriesTotal: 120000, series });
    assert.deepEqual(content.notes, ['The charts show 1,500 of the 120,000 readings of this run, evenly spaced.']);
});

test('two runs are set side by side, with what differs', () => {
    const a = { ...REST, run: RUN, logPath: null, logTail: [], seriesTotal: 3, series: history(3, (i) => ({ step: i, loss: 1 - i * 0.1 })) };
    const b = {
        ...REST,
        run: { ...RUN, id: 'exp-20261110-130000-ffff0000', metrics: { loss: 0.1 }, hyperparams: { lr: 0.001, name: 'run 7' } },
        logPath: null,
        logTail: [], seriesTotal: 3,
        series: history(3, (i) => ({ step: i, loss: 0.8 - i * 0.1 })),
    };
    const content = page.comparePage(a, b);
    assert.equal(content.mode, 'compare');
    assert.equal(content.title, 'train: two runs');
    assert.deepEqual(content.heads.map((head) => head.letter), ['A', 'B']);
    assert.equal(content.charts[0].lines.length, 2);
    assert.deepEqual(content.metrics.rows[0].cells, ['loss', '0.2', '0.1', '-50.0%']);
    assert.deepEqual(content.settings.rows.map((row) => [row.cells[0], row.quiet]), [
        ['lr', false],
        ['name', true],
    ]);
});

test('a comparison drawn against time says that both runs start at zero', () => {
    const a = { ...REST, run: RUN, logPath: null, logTail: [], seriesTotal: 2, series: history(2, () => ({ loss: 1 })) };
    const content = page.comparePage(a, a);
    assert.deepEqual(content.notes, ['Charts drawn against time start both runs at zero.']);
});

test('a run that failed shows the end of its log, and only such a run', () => {
    const tail = ['Traceback (most recent call last):', 'ValueError: the learning rate must be positive'];
    const failed = page.runPage({ ...REST, run: { ...RUN, state: 'failed' }, logPath: '/x/output.log', logTail: tail, seriesTotal: 0, series: [] });
    assert.deepEqual(failed.logEnd, tail);
    const done = page.runPage({ ...REST, run: RUN, logPath: '/x/output.log', logTail: tail, seriesTotal: 0, series: [] });
    assert.deepEqual(done.logEnd, []);
});

test('a script that counts epochs and no steps has its metrics drawn against epochs', () => {
    const epochs = [
        { t: 0.01, values: { epoch: 1, loss: 0.9 } },
        { t: 0.02, values: { epoch: 2, loss: 0.6 } },
        { t: 0.03, values: { epoch: 3, loss: 0.5 } },
    ];
    assert.equal(chart.axisFor([epochs], 'loss'), 'epoch');
    assert.deepEqual(chart.extract(epochs, 'loss', 'epoch'), [
        [1, 0.9],
        [2, 0.6],
        [3, 0.5],
    ]);
    // Steps come first where a script counts both.
    const both = epochs.map((point, i) => ({ t: point.t, values: { ...point.values, step: (i + 1) * 100 } }));
    assert.equal(chart.axisFor([both], 'loss'), 'step');
    // One run without epochs sends both back to time, which every reading has.
    const timed = [{ t: 1, values: { loss: 0.4 } }];
    assert.equal(chart.axisFor([epochs, timed], 'loss'), 'time');
    const at = chart.layout({ lines: [chart.extract(epochs, 'loss', 'epoch')], axis: 'epoch', width: 600, height: 240 });
    assert.equal(at.xTitle, 'epoch');
});

test('an amount is drawn from zero up when asked', () => {
    /** @type {[number, number][][]} */
    const lines = [
        [
            [1, 89.6],
            [3, 91.2],
            [5, 90.4],
        ],
    ];
    const lowest = (/** @type {ReturnType<typeof chart.layout>} */ at) => Number(at.yTicks[0].label);
    const highest = (/** @type {ReturnType<typeof chart.layout>} */ at) => Number(at.yTicks[at.yTicks.length - 1].label);
    const close = chart.layout({ lines, axis: 'time', width: 400, height: 200 });
    assert.ok(lowest(close) > 80, 'a course is drawn around its readings');
    const whole = chart.layout({ lines, axis: 'time', width: 400, height: 200, fromZero: true });
    assert.equal(lowest(whole), 0);
    assert.ok(highest(whole) >= 91.2);
    // Readings below zero are not cut off by it.
    const below = chart.layout({
        lines: [
            [
                [1, -2],
                [2, 3],
            ],
        ],
        axis: 'time',
        width: 400,
        height: 200,
        fromZero: true,
    });
    assert.ok(lowest(below) <= -2);
});
