// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * What the page of a run says, worked out from what zernel reported.
 *
 * The page itself (media/page.js) only lays this out. All wording and all
 * choices about what to show are made here, where they can be tested
 * without an editor.
 */

const chart = require('../media/chart.js');
const compare = require('./compare');
const format = require('./format');

/**
 * @typedef {import('./cli').RunDetail} RunDetail
 * @typedef {import('./cli').Run} Run
 *
 * @typedef {Object} Head
 * @property {string} letter A or B when two runs are compared, else empty
 * @property {string} id
 * @property {string} name
 * @property {string} state
 * @property {string} stateLabel
 * @property {[string, string][]} facts label and value
 * @property {boolean} hasLog
 *
 * @typedef {Object} Chart
 * @property {string} name
 * @property {'step' | 'epoch' | 'time'} axis
 * @property {string[]} latest the last value of each line, as text
 * @property {[number, number][][]} lines one per run
 *
 * @typedef {Object} Table
 * @property {string[]} columns
 * @property {{cells: string[], quiet: boolean}[]} rows
 * @property {string} empty what to say when there are no rows
 *
 * @typedef {Object} Page
 * @property {'run' | 'compare'} mode
 * @property {string} title
 * @property {Head[]} heads
 * @property {Chart[]} charts
 * @property {string} chartsEmpty what to say when there are no charts
 * @property {Table} metrics
 * @property {Table} settings
 * @property {string[]} notes
 * @property {string[]} logEnd the last lines of the log of a run that failed, else empty
 * @property {boolean} live true while a run shown is still going
 */

const NO_METRICS =
    'This run printed no metrics that zernel recognises. zernel reads values such as "loss: 0.42" or "accuracy=0.9" from what the script prints.';
const NO_HISTORY = 'No history was kept for this run, only its last values.';
const NO_SETTINGS =
    'The script was started without named arguments. Arguments such as --lr 0.001 are recorded here as the settings of a run.';

/**
 * @param {Run} run
 * @param {Date} now
 * @returns {[string, string][]}
 */
function facts(run, now) {
    /** @type {[string, string][]} */
    const rows = [];
    if (run.script) {
        rows.push(['Script', run.script]);
    }
    const started = format.dateTime(run.created_at);
    if (started) {
        rows.push(['Started', started]);
    }
    if (run.state === 'running') {
        const begun = new Date(run.created_at).getTime();
        if (Number.isFinite(begun)) {
            rows.push(['Running for', format.duration(Math.max(0, (now.getTime() - begun) / 1000))]);
        }
    } else if (run.duration_secs !== null) {
        rows.push(['Duration', format.duration(run.duration_secs)]);
    }
    if (run.git_commit) {
        rows.push(['Git commit', run.git_commit]);
    }
    return rows;
}

/**
 * @param {RunDetail} detail
 * @param {string} letter
 * @param {Date} now
 * @returns {Head}
 */
function head(detail, letter, now) {
    const run = detail.run;
    return {
        letter,
        id: run.id,
        name: run.name,
        state: run.state,
        stateLabel: format.stateLabel(run.state),
        facts: facts(run, now),
        hasLog: detail.logPath !== null,
    };
}

/**
 * @param {RunDetail[]} details
 * @returns {Chart[]}
 */
function charts(details) {
    const histories = details.map((d) => d.series);
    return chart.metricNames(histories).map((name) => {
        const axis = chart.axisFor(histories, name);
        const lines = histories.map((points) => chart.extract(points, name, axis));
        return {
            name,
            axis,
            lines,
            latest: lines.map((line) => (line.length > 0 ? format.number(line[line.length - 1][1]) : '')),
        };
    });
}

/**
 * @param {RunDetail} detail
 * @returns {string | null}
 */
function thinningNote(detail) {
    if (detail.seriesTotal <= detail.series.length) {
        return null;
    }
    const shown = detail.series.length.toLocaleString('en-US');
    const total = detail.seriesTotal.toLocaleString('en-US');
    return `The charts show ${shown} of the ${total} readings of this run, evenly spaced.`;
}

/**
 * The page of one run.
 * @param {RunDetail} detail
 * @param {Date} [now]
 * @returns {Page}
 */
function runPage(detail, now = new Date()) {
    const run = detail.run;
    const drawn = charts([detail]);
    const metricNames = Object.keys(run.metrics).sort();
    const settingNames = Object.keys(run.hyperparams).sort();

    const notes = [];
    const thinned = thinningNote(detail);
    if (thinned) {
        notes.push(thinned);
    }

    return {
        mode: 'run',
        title: run.name,
        heads: [head(detail, '', now)],
        charts: drawn,
        chartsEmpty: metricNames.length === 0 ? NO_METRICS : NO_HISTORY,
        metrics: {
            columns: ['Metric', 'Last value'],
            rows: metricNames.map((name) => ({ cells: [name, format.number(run.metrics[name])], quiet: false })),
            empty: NO_METRICS,
        },
        settings: {
            columns: ['Setting', 'Value'],
            rows: settingNames.map((name) => ({
                cells: [name, compare.settingText(run.hyperparams[name])],
                quiet: false,
            })),
            empty: NO_SETTINGS,
        },
        notes,
        // Where a run that failed says why. A run that went well does not
        // need its last lines on its page: the log is one click away.
        logEnd: run.state === 'failed' ? detail.logTail : [],
        live: run.state === 'running',
    };
}

/**
 * The page that sets two runs side by side.
 * @param {RunDetail} a
 * @param {RunDetail} b
 * @param {Date} [now]
 * @returns {Page}
 */
function comparePage(a, b, now = new Date()) {
    const drawn = charts([a, b]);
    const metricRows = compare.metricRows(a.run.metrics, b.run.metrics);
    const settingRows = compare.settingRows(a.run.hyperparams, b.run.hyperparams);

    const notes = [];
    for (const [letter, detail] of /** @type {[string, RunDetail][]} */ ([
        ['A', a],
        ['B', b],
    ])) {
        const thinned = thinningNote(detail);
        if (thinned) {
            notes.push(`${letter}: ${thinned}`);
        }
    }
    if (drawn.some((c) => c.axis === 'time')) {
        notes.push('Charts drawn against time start both runs at zero.');
    }

    return {
        mode: 'compare',
        title: a.run.name === b.run.name ? `${a.run.name}: two runs` : `${a.run.name} and ${b.run.name}`,
        heads: [head(a, 'A', now), head(b, 'B', now)],
        charts: drawn,
        chartsEmpty: metricRows.length === 0 ? 'Neither run printed metrics that zernel recognises.' : 'No history was kept for these runs, only their last values.',
        metrics: {
            columns: ['Metric', 'A', 'B', 'Change from A to B'],
            rows: metricRows.map((row) => ({ cells: [row.name, row.a, row.b, row.change], quiet: false })),
            empty: 'Neither run printed metrics that zernel recognises.',
        },
        settings: {
            columns: ['Setting', 'A', 'B'],
            rows: settingRows.map((row) => ({ cells: [row.name, row.a, row.b], quiet: !row.differs })),
            empty: 'Neither run was started with named arguments.',
        },
        notes,
        logEnd: [],
        live: a.run.state === 'running' || b.run.state === 'running',
    };
}

module.exports = { comparePage, runPage };
