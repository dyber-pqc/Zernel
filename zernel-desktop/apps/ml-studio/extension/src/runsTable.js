// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * The table of all runs, worked out from what zernel reported and from
 * what the user chose to see.
 *
 * The page itself (media/runs.js) only lays this out. Which columns there
 * are, how a run is filtered and how the rows are ordered is decided here,
 * where it can be tested without an editor.
 *
 * The table orders and filters. It does not say which run is better:
 * whether a lower or a higher value is good depends on the metric.
 */

const compare = require('./compare');
const format = require('./format');

/**
 * @typedef {import('./cli').Run} Run
 *
 * What the user chose.
 * @typedef {Object} View
 * @property {string} filter words that a run has to hold
 * @property {string | null} tag only runs with this tag
 * @property {{key: string, descending: boolean}} sort
 * @property {string[] | null} columns the columns to show, or null for the usual ones
 *
 * @typedef {Object} Column
 * @property {string} key
 * @property {string} label
 * @property {'Run' | 'Results' | 'Settings' | 'Machine'} group
 * @property {boolean} numeric right-aligned, and ordered as numbers
 *
 * @typedef {Object} Cell
 * @property {string} text
 * @property {string} [title] the whole of a text that is shown cut
 *
 * @typedef {Object} Row
 * @property {string} id
 * @property {string} name
 * @property {string} state
 * @property {string} stateLabel
 * @property {string[]} tags
 * @property {Cell[]} cells one for each shown column
 *
 * @typedef {Object} RunsTable
 * @property {(Column & {sorted: 'ascending' | 'descending' | 'none'})[]} columns the shown ones
 * @property {Row[]} rows
 * @property {number} total runs before filtering
 * @property {string[]} tags every tag any run has
 * @property {(Column & {shown: boolean})[]} choices every column there is, for choosing
 * @property {string} summary how many runs are shown, in words
 * @property {string} empty what to say when no run is shown
 * @property {boolean} live true while a run is still going
 */

/** How many metrics and settings are shown before the user chooses. */
const USUAL_OF_EACH = 3;
/** Metrics that count how far a run is and say nothing about how it went. */
const COUNTERS = new Set(['step', 'steps', 'epoch', 'epochs', 'iteration', 'iter', 'batch']);

/** @type {View} */
const DEFAULT_VIEW = Object.freeze({ filter: '', tag: null, sort: Object.freeze({ key: 'started', descending: true }), columns: null });

/** What a run is, at the start of a row. @type {Column[]} */
const FIXED = [
    { key: 'state', label: 'State', group: 'Run', numeric: false },
    { key: 'name', label: 'Name', group: 'Run', numeric: false },
    { key: 'tags', label: 'Tags', group: 'Run', numeric: false },
    { key: 'started', label: 'Started', group: 'Run', numeric: false },
    { key: 'duration', label: 'Duration', group: 'Run', numeric: true },
];

/** What is long or seldom looked at, at the end of a row. @type {Column[]} */
const TRAILING = [
    { key: 'note', label: 'Note', group: 'Run', numeric: false },
    { key: 'script', label: 'Script', group: 'Run', numeric: false },
    { key: 'commit', label: 'Git commit', group: 'Run', numeric: false },
    { key: 'id', label: 'ID', group: 'Run', numeric: false },
];

/** @type {Column[]} */
const MACHINE = [
    { key: 'use:memory', label: 'Memory at most', group: 'Machine', numeric: true },
    { key: 'use:cpu', label: 'Processor, mean', group: 'Machine', numeric: true },
    { key: 'use:gpu', label: 'GPU busy, mean', group: 'Machine', numeric: true },
    { key: 'use:gpumem', label: 'GPU memory at most', group: 'Machine', numeric: true },
];

/**
 * Names that the most runs have, the most common first.
 * @param {Run[]} runs
 * @param {(run: Run) => string[]} names
 */
function byHowCommon(runs, names) {
    /** @type {Map<string, number>} */
    const counts = new Map();
    for (const run of runs) {
        for (const name of names(run)) {
            counts.set(name, (counts.get(name) ?? 0) + 1);
        }
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([name]) => name);
}

/**
 * Every column there is for these runs.
 * @param {Run[]} runs
 * @returns {Column[]}
 */
function allColumns(runs) {
    const metrics = byHowCommon(runs, (run) => Object.keys(run.metrics));
    const settings = byHowCommon(runs, (run) => Object.keys(run.hyperparams));
    return [
        ...FIXED,
        ...metrics.map((name) => /** @type {Column} */ ({ key: `metric:${name}`, label: name, group: 'Results', numeric: true })),
        ...settings.map((name) => /** @type {Column} */ ({ key: `setting:${name}`, label: name, group: 'Settings', numeric: false })),
        ...MACHINE,
        ...TRAILING,
    ];
}

/**
 * The columns shown before the user chooses: what tells runs apart at a
 * glance, and no more than fits a window.
 * @param {Column[]} all
 * @param {Run[]} runs
 * @returns {string[]}
 */
function usualColumns(all, runs) {
    const keys = ['state', 'name', 'tags', 'started', 'duration'];
    const results = all.filter((column) => column.group === 'Results' && !COUNTERS.has(column.label.toLowerCase()));
    keys.push(...results.slice(0, USUAL_OF_EACH).map((column) => column.key));
    keys.push(
        ...all
            .filter((column) => column.group === 'Settings')
            .slice(0, USUAL_OF_EACH)
            .map((column) => column.key),
    );
    if (runs.some((run) => run.usage?.rssPeakMib != null)) {
        keys.push('use:memory');
    }
    if (runs.some((run) => run.usage?.gpu?.utilMean != null)) {
        keys.push('use:gpu');
    }
    if (runs.some((run) => run.note)) {
        keys.push('note');
    }
    return keys;
}

/**
 * The value a run has in a column: as a number where it is one, and as
 * the text to show. A run that has no value there gives an empty text.
 * @param {Run} run
 * @param {string} key
 * @param {Date} now
 * @returns {{number: number | null, text: string, title?: string}}
 */
function value(run, key, now) {
    /** @type {(n: number | null | undefined, text: (n: number) => string) => {number: number | null, text: string}} */
    const figure = (n, text) => (n === null || n === undefined || !Number.isFinite(n) ? { number: null, text: '' } : { number: n, text: text(n) });
    if (key.startsWith('metric:')) {
        return figure(run.metrics[key.slice(7)], format.number);
    }
    if (key.startsWith('setting:')) {
        const name = key.slice(8);
        if (!(name in run.hyperparams)) {
            return { number: null, text: '' };
        }
        const raw = run.hyperparams[name];
        return { number: typeof raw === 'number' && Number.isFinite(raw) ? raw : null, text: compare.settingText(raw) };
    }
    switch (key) {
        case 'state':
            return { number: null, text: format.stateLabel(run.state) };
        case 'name':
            return { number: null, text: run.name };
        case 'tags':
            return { number: null, text: run.tags.join(' ') };
        case 'started': {
            const at = new Date(run.created_at).getTime();
            return { number: Number.isFinite(at) ? at : null, text: format.when(run.created_at, now) ?? '', title: format.dateTime(run.created_at) };
        }
        case 'duration': {
            const begun = new Date(run.created_at).getTime();
            const going = run.state === 'running' && Number.isFinite(begun) ? Math.max(0, (now.getTime() - begun) / 1000) : null;
            return figure(going ?? run.duration_secs, format.duration);
        }
        case 'note': {
            const note = run.note ?? '';
            const line = note.replace(/\s+/g, ' ');
            return line.length > 80 ? { number: null, text: `${line.slice(0, 77)}...`, title: note } : { number: null, text: line };
        }
        case 'script':
            return { number: null, text: run.script ?? '' };
        case 'commit':
            return { number: null, text: run.git_commit ?? '' };
        case 'id':
            return { number: null, text: run.id };
        case 'use:memory':
            return figure(run.usage?.rssPeakMib, (mib) => format.memory(mib * 1024 * 1024));
        case 'use:cpu':
            return figure(run.usage?.cpuMean, (percent) => `${Math.round(percent)}%`);
        case 'use:gpu':
            return figure(run.usage?.gpu?.utilMean, (percent) => `${Math.round(percent)}%`);
        case 'use:gpumem':
            return figure(run.usage?.gpu?.runMemPeakMib, (mib) => format.memory(mib * 1024 * 1024));
        default:
            return { number: null, text: '' };
    }
}

/**
 * True when a run holds every word of the filter, in its name, id, script,
 * state, tags, note, or in a setting.
 * @param {Run} run
 * @param {string[]} words lower case
 */
function holds(run, words) {
    if (words.length === 0) {
        return true;
    }
    const settings = Object.entries(run.hyperparams).map(([name, raw]) => `${name}=${compare.settingText(raw)}`);
    const text = [run.name, run.id, run.script ?? '', format.stateLabel(run.state), run.tags.join(' '), run.note ?? '', run.git_commit ?? '', ...settings]
        .join('\n')
        .toLowerCase();
    return words.every((word) => text.includes(word));
}

/**
 * Orders runs by a column. A run with no value there comes last, whichever
 * way the column is ordered: an empty cell is not the smallest value.
 * @param {Run[]} runs
 * @param {Column} column
 * @param {boolean} descending
 * @param {Date} now
 */
function order(runs, column, descending, now) {
    const keyed = runs.map((run) => ({ run, value: value(run, column.key, now) }));
    const byNumber = column.numeric || column.key === 'started' || keyed.every(({ value: v }) => v.text === '' || v.number !== null);
    keyed.sort((a, b) => {
        const emptyA = byNumber ? a.value.number === null : a.value.text === '';
        const emptyB = byNumber ? b.value.number === null : b.value.text === '';
        if (emptyA || emptyB) {
            return emptyA === emptyB ? 0 : emptyA ? 1 : -1;
        }
        const way = byNumber
            ? /** @type {number} */ (a.value.number) - /** @type {number} */ (b.value.number)
            : a.value.text.localeCompare(b.value.text, undefined, { numeric: true, sensitivity: 'base' });
        return descending ? -way : way;
    });
    return keyed.map(({ run }) => run);
}

/**
 * A view as the user may have left it, made whole: what is not a choice
 * this version knows falls back to the usual one.
 * @param {unknown} raw
 * @returns {View}
 */
function toView(raw) {
    const given = raw !== null && typeof raw === 'object' ? /** @type {Record<string, unknown>} */ (raw) : {};
    const sort = given.sort !== null && typeof given.sort === 'object' ? /** @type {Record<string, unknown>} */ (given.sort) : {};
    return {
        filter: typeof given.filter === 'string' ? given.filter.slice(0, 200) : '',
        tag: typeof given.tag === 'string' && given.tag !== '' ? given.tag : null,
        sort: { key: typeof sort.key === 'string' ? sort.key : DEFAULT_VIEW.sort.key, descending: typeof sort.descending === 'boolean' ? sort.descending : DEFAULT_VIEW.sort.descending },
        columns: Array.isArray(given.columns) ? given.columns.filter((key) => typeof key === 'string').slice(0, 60) : null,
    };
}

/**
 * @param {Run[]} runs every run zernel listed
 * @param {View} view
 * @param {Date} [now]
 * @returns {RunsTable}
 */
function runsTable(runs, view, now = new Date()) {
    const all = allColumns(runs);
    const known = new Map(all.map((column) => [column.key, column]));
    const chosen = (view.columns ?? usualColumns(all, runs)).filter((key) => known.has(key));
    // A table without the name of the run is not a table of runs.
    const shownKeys = chosen.includes('name') ? chosen : ['name', ...chosen];
    const shown = all.filter((column) => shownKeys.includes(column.key));

    const tags = [...new Set(runs.flatMap((run) => run.tags))].sort((a, b) => a.localeCompare(b));
    const tag = view.tag !== null && tags.includes(view.tag) ? view.tag : null;
    const words = view.filter.toLowerCase().split(/\s+/).filter(Boolean);
    const kept = runs.filter((run) => (tag === null || run.tags.includes(tag)) && holds(run, words));

    const sortColumn = known.get(view.sort.key) ?? /** @type {Column} */ (known.get('started'));
    const ordered = order(kept, sortColumn, view.sort.descending, now);

    const filtered = kept.length !== runs.length;
    return {
        columns: shown.map((column) => ({ ...column, sorted: column.key === sortColumn.key ? (view.sort.descending ? 'descending' : 'ascending') : 'none' })),
        rows: ordered.map((run) => ({
            id: run.id,
            name: run.name,
            state: run.state,
            stateLabel: format.stateLabel(run.state),
            tags: run.tags,
            cells: shown.map((column) => {
                const v = value(run, column.key, now);
                return v.title ? { text: v.text, title: v.title } : { text: v.text };
            }),
        })),
        total: runs.length,
        tags,
        choices: all.map((column) => ({ ...column, shown: shownKeys.includes(column.key) })),
        summary: filtered ? `${kept.length} of ${runs.length} runs` : runs.length === 1 ? '1 run' : `${runs.length} runs`,
        empty: runs.length === 0 ? 'No runs yet. Run a Python file as an experiment and it is listed here.' : 'No run matches. Change the filter or the tag.',
        live: runs.some((run) => run.state === 'running'),
    };
}

module.exports = { DEFAULT_VIEW, allColumns, runsTable, toView, usualColumns };
