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
 * @property {boolean} canFollow a run on a machine that nobody follows now
 * @property {string} followNote what to say about such a run, else empty
 *
 * @typedef {Object} Chart
 * @property {string} name
 * @property {string} [title] what to call it on the page, where that is not its name
 * @property {boolean} [fromZero] drawn from zero up: an amount, not a course
 * @property {'step' | 'epoch' | 'time'} axis
 * @property {string[]} latest the last value of each line, as text
 * @property {[number, number][][]} lines one per run
 *
 * @typedef {Object} Said what the owner of a run wrote about it
 * @property {string[]} tags
 * @property {string} note
 *
 * @typedef {Object} Files the files a run wrote
 * @property {string} title
 * @property {{path: string, size: string, written: string, checkpoint: boolean, canSave: boolean, canFetch: boolean, fetched: boolean}[]} rows
 * @property {string} note
 *
 * @typedef {Object} Use what a run used of the machine
 * @property {[string, string][]} facts
 * @property {Chart[]} charts
 * @property {string} note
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
 * @property {Said | null} said null where two runs are compared
 * @property {Files | null} files null where there is no list of them to show
 * @property {Use | null} use null where there is nothing to say about it
 */

const MIB = 1024 * 1024;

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
    if (run.machine) {
        rows.push(['Ran on', run.machine.address ? `${run.machine.name} (${run.machine.address})` : run.machine.name]);
        rows.push(['Key exchange', run.machine.kexLabel ?? 'not read']);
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
        canFollow: run.state === 'unfollowed',
        followNote:
            run.state === 'unfollowed'
                ? `This run started on ${run.machine?.name ?? 'a machine'} and nobody follows it now: the connection was lost, or zernel was closed. It may well go on there. Follow it again to see where it stands; what it printed meanwhile comes first.`
                : '',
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
 * The files a run wrote in the folder it was started in.
 * @param {RunDetail} detail
 * @returns {Files | null}
 */
function filesOf(detail) {
    const machine = detail.outputs?.machine ?? detail.run.machine?.name ?? null;
    const title = machine ? `Files it wrote on ${machine}` : 'Files it wrote';
    if (detail.outputs === null) {
        // A list is made when a run ends. A run from before lists were
        // made has none, and nothing is said about what it may have written.
        return detail.run.state === 'running' || detail.run.state === 'unfollowed'
            ? { title, rows: [], note: 'The files this run writes are listed when it has ended.' }
            : null;
    }
    const onMachine = detail.outputs.machine !== null;
    const rows = detail.outputs.files.map((file) => {
        // A file on a machine is saved from its copy here, once fetched.
        const here = !onMachine || file.here === true;
        return {
            path: file.path,
            size: format.memory(file.sizeBytes),
            written: format.dateTime(file.writtenAt),
            checkpoint: file.checkpoint,
            // Saving needs the folder the path is from.
            canSave: file.checkpoint && detail.cwd !== null && here,
            canFetch: onMachine && !here && detail.cwd !== null,
            fetched: onMachine && here,
        };
    });
    if (rows.length === 0) {
        return { title, rows, note: onMachine ? `This run wrote no files in its folder on ${machine}.` : 'This run wrote no files in the folder it was started in.' };
    }
    const more = detail.outputs.truncated ? ' The folder was not looked through to the end, so there may be more.' : '';
    if (onMachine) {
        return {
            title,
            rows,
            note: `Written in the copy of the folder on ${machine} while the run was going. They stay there: Fetch brings one to the same place in the folder here, which a checkpoint must be in to be saved as a model.${more}`,
        };
    }
    return {
        title,
        rows,
        note: `Written in the folder the run was started in while it was going. A file another program wrote there in that time is listed too.${more}`,
    };
}

/**
 * One line of a chart from the looks at a run.
 * @param {RunDetail} detail
 * @param {(point: import('./cli').UsagePoint) => number | null} pick
 * @returns {[number, number][]}
 */
function useLine(detail, pick) {
    /** @type {[number, number][]} */
    const line = [];
    for (const point of detail.usageSeries) {
        const value = pick(point);
        if (value !== null) {
            line.push([point.t, value]);
        }
    }
    return line;
}

/**
 * What a run used of the machine.
 * @param {RunDetail} detail
 * @returns {Use | null}
 */
function useOf(detail) {
    const usage = detail.run.usage;
    if (usage === null) {
        if (detail.run.state === 'running') {
            return null;
        }
        return {
            facts: [],
            charts: [],
            note: 'There are no figures on what this run used of the machine. It was over before the first look at it, or it is from before zernel took such looks.',
        };
    }
    const percent = (/** @type {number} */ value) => `${Math.round(value)}%`;
    const memory = (/** @type {number} */ mib) => format.memory(mib * MIB);
    /** @type {[string, string][]} */
    const facts = [];
    if (usage.rssPeakMib !== null) {
        facts.push(['Memory at most', memory(usage.rssPeakMib)]);
    }
    if (usage.cpuMean !== null) {
        facts.push(['Processor, mean', `${percent(usage.cpuMean)} of one core`]);
    }
    if (usage.cpuPeak !== null) {
        facts.push(['Processor at most', `${percent(usage.cpuPeak)} of one core`]);
    }
    if (usage.gpu) {
        const over = usage.gpu.count > 1 ? ` over ${usage.gpu.count} GPUs` : '';
        if (usage.gpu.utilMean !== null) {
            facts.push(['GPU busy, mean', `${percent(usage.gpu.utilMean)}${over}`]);
        }
        if (usage.gpu.runMemPeakMib !== null) {
            facts.push(['GPU memory of this run at most', memory(usage.gpu.runMemPeakMib)]);
        }
        if (usage.gpu.memPeakMib !== null) {
            facts.push(['GPU memory in use on the machine at most', memory(usage.gpu.memPeakMib)]);
        }
    }
    /** @type {[string, string, (point: import('./cli').UsagePoint) => number | null, (value: number) => string][]} */
    const drawn = [
        ['use:cpu', 'Processor, percent of one core', (point) => point.cpu, percent],
        ['use:memory', 'Memory, MiB', (point) => point.rssMib, memory],
        ['use:gpu', 'GPU busy, percent', (point) => point.gpuUtil, percent],
        ['use:gpumem', 'GPU memory of this run, MiB', (point) => point.gpuMemRunMib, memory],
    ];
    /** @type {Chart[]} */
    const charts = [];
    for (const [name, title, pick, show] of drawn) {
        const line = useLine(detail, pick);
        // One look is a figure, not a course over time.
        if (line.length >= 2) {
            charts.push({ name, title, axis: 'time', fromZero: true, lines: [line], latest: [show(line[line.length - 1][1])] });
        }
    }
    const looks = usage.samples === 1 ? 'one look' : `${usage.samples.toLocaleString('en-US')} looks`;
    const gpu = usage.gpu ? '' : ' No NVIDIA GPU was seen while it ran.';
    return {
        facts,
        charts,
        note: `From ${looks} at the processes of the run while it was going. What happened between two looks is not in these figures.${gpu}`,
    };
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
        said: { tags: run.tags, note: run.note ?? '' },
        files: filesOf(detail),
        use: useOf(detail),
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
        said: null,
        files: null,
        use: null,
    };
}

module.exports = { comparePage, runPage };
