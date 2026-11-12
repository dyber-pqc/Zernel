// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * The zernel command, as ML Studio uses it.
 *
 * Runs and models are kept and interpreted by zernel. This file only asks
 * it for JSON (`zernel exp list --json` and friends) and checks that what
 * comes back has the shape documented in docs/cli.md of the Zernel
 * repository. It does not touch the editor, so it is tested with plain
 * Node.
 */

const { execFile } = require('node:child_process');

/** The newest `schema` of zernel's JSON this version understands. */
const SCHEMA = 1;
const TIMEOUT_MS = 15000;
const MAX_OUTPUT = 64 * 1024 * 1024;

/**
 * @typedef {Object} Run
 * @property {string} id
 * @property {string} name
 * @property {string} state running, done, failed, interrupted or queued
 * @property {string | null} script
 * @property {string | null} git_commit
 * @property {string} created_at
 * @property {string | null} finished_at
 * @property {number | null} duration_secs
 * @property {Record<string, number>} metrics the latest value of each
 * @property {Record<string, unknown>} hyperparams
 */

/**
 * @typedef {Object} Point
 * @property {number} t seconds since the run started
 * @property {Record<string, number>} values
 */

/**
 * @typedef {Object} RunDetail
 * @property {Run} run
 * @property {string | null} logPath
 * @property {string[]} logTail the last lines of the log
 * @property {number} seriesTotal readings before thinning
 * @property {Point[]} series
 */

/**
 * @typedef {Object} Model
 * @property {string} name
 * @property {string} tag
 * @property {string} version
 * @property {number} sizeBytes
 * @property {string} savedAt
 * @property {string | null} gitCommit
 * @property {string} path
 */

/**
 * @typedef {Object} DatasetColumn
 * @property {string} name
 * @property {string} kind integer, number, boolean, text, nested, mixed or empty
 * @property {number} missing rows with no value
 * @property {number} distinct different values, a lower bound when capped
 * @property {boolean} distinctCapped
 * @property {number | null} min
 * @property {number | null} max
 * @property {number | null} mean
 * @property {number | null} stdDev
 * @property {number | null} minLength
 * @property {number | null} maxLength
 * @property {{value: string, count: number}[]} top most frequent first
 */

/**
 * @typedef {Object} Dataset
 * @property {string} path
 * @property {string} format csv, tsv or jsonl
 * @property {number} sizeBytes
 * @property {number} rows
 * @property {DatasetColumn[]} columns
 * @property {number | null} duplicateRows null when the file is too long to say
 * @property {string | null} labelColumn
 * @property {{kind: string, column: string | null, message: string}[]} findings
 * @property {string[][]} preview the first rows, one cell for each column
 */

/**
 * Why zernel could not be asked, or could not be understood.
 *  - missing: there is no such command on this machine
 *  - old: the command is there but has no JSON output
 *  - failed: it ran and reported an error
 *  - format: it answered with something this version cannot read
 */
class CliError extends Error {
    /**
     * @param {'missing' | 'old' | 'failed' | 'format'} kind
     * @param {string} message
     */
    constructor(kind, message) {
        super(message);
        this.name = 'CliError';
        this.kind = kind;
    }
}

/**
 * Runs the command and gives what it printed.
 * @param {string} binary
 * @param {string[]} args
 * @param {number} [timeoutMs]
 * @returns {Promise<string>}
 */
function run(binary, args, timeoutMs = TIMEOUT_MS) {
    return new Promise((resolve, reject) => {
        execFile(
            binary,
            args,
            { timeout: timeoutMs, maxBuffer: MAX_OUTPUT, windowsHide: true },
            (error, stdout, stderr) => {
                if (!error) {
                    resolve(stdout);
                    return;
                }
                reject(explain(binary, args, error, stderr, timeoutMs));
            },
        );
    });
}

/**
 * @param {string} binary
 * @param {string[]} args
 * @param {import('node:child_process').ExecFileException} error
 * @param {string} stderr
 * @param {number} [timeoutMs]
 * @returns {CliError}
 */
function explain(binary, args, error, stderr, timeoutMs = TIMEOUT_MS) {
    if (error.code === 'ENOENT' || error.code === 'EACCES') {
        return new CliError('missing', `The command "${binary}" was not found or cannot be run.`);
    }
    const said = String(stderr || '').trim();
    // An argument parser that does not know --json says so by name.
    if (args.includes('--json') && /--json/.test(said) && /unexpected argument|unrecognized|unknown/i.test(said)) {
        return new CliError('old', `"${binary}" does not know --json: it is older than ML Studio needs.`);
    }
    if (error.killed) {
        return new CliError('failed', `"${binary} ${args.join(' ')}" did not answer within ${timeoutMs / 1000} seconds.`);
    }
    const first = said.split('\n').find((line) => line.trim() !== '') ?? `exit code ${error.code}`;
    return new CliError('failed', first.replace(/^error:\s*/i, ''));
}

/**
 * @param {string} text
 * @param {string} what
 * @returns {Record<string, unknown>}
 */
function parseEnvelope(text, what) {
    let json;
    try {
        json = JSON.parse(text);
    } catch {
        throw new CliError('format', `zernel did not answer with JSON for ${what}.`);
    }
    if (json === null || typeof json !== 'object' || Array.isArray(json)) {
        throw new CliError('format', `zernel answered with something unexpected for ${what}.`);
    }
    if (typeof json.schema !== 'number') {
        throw new CliError('format', `The answer of zernel for ${what} has no schema number.`);
    }
    if (json.schema > SCHEMA) {
        throw new CliError(
            'format',
            `zernel answers in a newer format (${json.schema}) than this version of ML Studio reads (${SCHEMA}). Update ML Studio.`,
        );
    }
    return json;
}

/** @param {unknown} value */
function text(value) {
    return typeof value === 'string' ? value : null;
}

/** @param {unknown} value */
function finite(value) {
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/**
 * Keeps the entries of an object whose values are numbers.
 * @param {unknown} value
 * @returns {Record<string, number>}
 */
function numbers(value) {
    /** @type {Record<string, number>} */
    const out = {};
    if (value !== null && typeof value === 'object' && !Array.isArray(value)) {
        for (const [key, v] of Object.entries(value)) {
            if (typeof v === 'number' && Number.isFinite(v)) {
                out[key] = v;
            }
        }
    }
    return out;
}

/**
 * @param {unknown} raw
 * @returns {Run}
 */
function toRun(raw) {
    if (raw === null || typeof raw !== 'object') {
        throw new CliError('format', 'A run in the answer of zernel is not an object.');
    }
    const r = /** @type {Record<string, unknown>} */ (raw);
    const id = text(r.id);
    if (!id) {
        throw new CliError('format', 'A run in the answer of zernel has no id.');
    }
    const params = r.hyperparams;
    return {
        id,
        name: text(r.name) ?? id,
        state: text(r.state) ?? 'unknown',
        script: text(r.script),
        git_commit: text(r.git_commit),
        created_at: text(r.created_at) ?? '',
        finished_at: text(r.finished_at),
        duration_secs: finite(r.duration_secs),
        metrics: numbers(r.metrics),
        hyperparams:
            params !== null && typeof params === 'object' && !Array.isArray(params)
                ? /** @type {Record<string, unknown>} */ (params)
                : {},
    };
}

/**
 * @param {string} output what `zernel exp list --json` printed
 * @returns {Run[]}
 */
function parseList(output) {
    const json = parseEnvelope(output, 'the list of runs');
    if (!Array.isArray(json.runs)) {
        throw new CliError('format', 'The answer of zernel has no list of runs.');
    }
    return json.runs.map(toRun);
}

/**
 * @param {string} output what `zernel exp show <id> --json` printed
 * @returns {RunDetail}
 */
function parseShow(output) {
    const json = parseEnvelope(output, 'a run');
    const series = Array.isArray(json.series) ? json.series : [];
    /** @type {Point[]} */
    const points = [];
    for (const raw of series) {
        if (raw === null || typeof raw !== 'object') {
            continue;
        }
        const t = finite(/** @type {Record<string, unknown>} */ (raw).t);
        if (t === null) {
            continue;
        }
        points.push({ t, values: numbers(/** @type {Record<string, unknown>} */ (raw).values) });
    }
    return {
        run: toRun(json.run),
        logPath: text(json.log_path),
        logTail: Array.isArray(json.log_tail) ? json.log_tail.filter((line) => typeof line === 'string') : [],
        seriesTotal: finite(json.series_total) ?? points.length,
        series: points,
    };
}

/**
 * @param {string} output what `zernel model list --json` printed
 * @returns {Model[]}
 */
function parseModels(output) {
    const json = parseEnvelope(output, 'the list of models');
    if (!Array.isArray(json.models)) {
        throw new CliError('format', 'The answer of zernel has no list of models.');
    }
    /** @type {Model[]} */
    const models = [];
    for (const raw of json.models) {
        if (raw === null || typeof raw !== 'object') {
            continue;
        }
        const m = /** @type {Record<string, unknown>} */ (raw);
        const name = text(m.name);
        const path = text(m.path);
        if (!name || !path) {
            continue;
        }
        models.push({
            name,
            tag: text(m.tag) ?? 'latest',
            version: text(m.version) ?? '',
            sizeBytes: finite(m.size_bytes) ?? 0,
            savedAt: text(m.saved_at) ?? '',
            gitCommit: text(m.git_commit),
            path,
        });
    }
    return models;
}

/**
 * @param {string} output what `zernel data profile <file> --json` printed
 * @returns {Dataset}
 */
function parseProfile(output) {
    const json = parseEnvelope(output, 'a dataset');
    if (!Array.isArray(json.columns)) {
        throw new CliError('format', 'The answer of zernel has no list of columns.');
    }
    /** @type {DatasetColumn[]} */
    const columns = [];
    for (const raw of json.columns) {
        if (raw === null || typeof raw !== 'object') {
            continue;
        }
        const c = /** @type {Record<string, unknown>} */ (raw);
        const top = Array.isArray(c.top) ? c.top : [];
        columns.push({
            name: text(c.name) ?? '',
            kind: text(c.kind) ?? 'unknown',
            missing: finite(c.missing) ?? 0,
            distinct: finite(c.distinct) ?? 0,
            distinctCapped: c.distinct_capped === true,
            min: finite(c.min),
            max: finite(c.max),
            mean: finite(c.mean),
            stdDev: finite(c.std_dev),
            minLength: finite(c.min_length),
            maxLength: finite(c.max_length),
            top: top
                .filter((entry) => entry !== null && typeof entry === 'object')
                .map((entry) => ({ value: String(entry.value ?? ''), count: finite(entry.count) ?? 0 })),
        });
    }
    const findings = Array.isArray(json.findings) ? json.findings : [];
    const preview = json.preview !== null && typeof json.preview === 'object' ? /** @type {Record<string, unknown>} */ (json.preview).rows : null;
    return {
        path: text(json.path) ?? '',
        format: text(json.format) ?? '',
        sizeBytes: finite(json.size_bytes) ?? 0,
        rows: finite(json.rows) ?? 0,
        columns,
        duplicateRows: finite(json.duplicate_rows),
        labelColumn: text(json.label_column),
        findings: findings
            .filter((entry) => entry !== null && typeof entry === 'object' && typeof entry.message === 'string')
            .map((entry) => ({ kind: String(entry.kind ?? ''), column: text(entry.column), message: entry.message })),
        preview: Array.isArray(preview)
            ? preview.filter(Array.isArray).map((row) => row.map((cell) => (typeof cell === 'string' ? cell : String(cell ?? ''))))
            : [],
    };
}

/**
 * Summarises a data file. A large file takes a while to read through, so
 * this waits far longer than the other questions do.
 * @param {string} binary
 * @param {string} file
 */
async function profileDataset(binary, file) {
    return parseProfile(await run(binary, ['data', 'profile', file, '--json'], 180000));
}

/**
 * @param {string} binary
 * @param {number} limit
 */
async function listRuns(binary, limit) {
    return parseList(await run(binary, ['exp', 'list', '--json', '--limit', String(limit)]));
}

/**
 * @param {string} binary
 * @param {string} id
 * @param {number} [points]
 */
async function showRun(binary, id, points = 1500) {
    return parseShow(await run(binary, ['exp', 'show', id, '--json', '--points', String(points)]));
}

/** @param {string} binary */
async function listModels(binary) {
    return parseModels(await run(binary, ['model', 'list', '--json']));
}

/**
 * @param {string} binary
 * @param {string} id
 */
async function deleteRun(binary, id) {
    await run(binary, ['exp', 'delete', id]);
}

/**
 * @typedef {Object} Tool
 * @property {string} name what `zernel install` calls it
 * @property {string} summary
 * @property {'python' | 'server'} kind
 * @property {boolean} installed
 * @property {string | null} version
 * @property {boolean | null} running servers only: whether it answers now
 * @property {boolean} needsNvidiaGpu of use only with an NVIDIA GPU
 */

/**
 * @typedef {Object} Tools
 * @property {{path: string, exists: boolean, python: string, pythonVersion: string | null, source: string}} environment
 * @property {'working' | 'no_driver' | 'none'} nvidiaGpu
 * @property {Tool[]} tools
 */

/**
 * @param {string} output what `zernel install --list --json` printed
 * @returns {Tools}
 */
function parseTools(output) {
    const json = parseEnvelope(output, 'the list of tools');
    if (!Array.isArray(json.tools)) {
        throw new CliError('format', 'The answer of zernel has no list of tools.');
    }
    /** @type {Tool[]} */
    const tools = [];
    for (const raw of json.tools) {
        if (raw === null || typeof raw !== 'object') {
            continue;
        }
        const t = /** @type {Record<string, unknown>} */ (raw);
        const name = text(t.name);
        // A name goes on a command line, so only plain ones are taken.
        if (!name || !/^[a-z0-9][a-z0-9._-]{0,39}$/.test(name)) {
            continue;
        }
        tools.push({
            name,
            summary: text(t.summary) ?? '',
            kind: t.kind === 'server' ? 'server' : 'python',
            installed: t.installed === true,
            version: text(t.version),
            running: typeof t.running === 'boolean' ? t.running : null,
            needsNvidiaGpu: t.needs_nvidia_gpu === true,
        });
    }
    const env = json.environment !== null && typeof json.environment === 'object' ? /** @type {Record<string, unknown>} */ (json.environment) : {};
    const gpu = text(json.nvidia_gpu);
    return {
        environment: {
            path: text(env.path) ?? '',
            exists: env.exists === true,
            python: text(env.python) ?? '',
            pythonVersion: text(env.python_version),
            source: text(env.source) ?? 'system',
        },
        nvidiaGpu: gpu === 'working' || gpu === 'no_driver' ? gpu : 'none',
        tools,
    };
}

/**
 * The state of a tool in a few words, for the list.
 * @param {Tool} tool
 * @param {Tools['nvidiaGpu']} gpu
 */
function toolState(tool, gpu) {
    if (!tool.installed) {
        return tool.needsNvidiaGpu && gpu !== 'working' ? 'needs an NVIDIA GPU' : 'not installed';
    }
    const version = tool.version ?? 'installed';
    if (tool.running === null) {
        return version;
    }
    return `${version}, ${tool.running ? 'running' : 'not running'}`;
}

/**
 * The ML tools `zernel install` knows, and which are installed. Looking
 * takes a moment longer than the other questions: Python is asked.
 * @param {string} binary
 */
async function listTools(binary) {
    return parseTools(await run(binary, ['install', '--list', '--json'], 30000));
}

/** A project name `zernel init` takes: a plain folder name. */
const PROJECT_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/**
 * Makes a new project folder with `zernel init`.
 * @param {string} binary
 * @param {string} parent the folder the project goes into
 * @param {string} name
 * @returns {Promise<string>} what zernel printed
 */
function initProject(binary, parent, name) {
    if (!PROJECT_NAME.test(name)) {
        return Promise.reject(new CliError('failed', 'A project name is letters, digits, dots, dashes and underscores, and starts with a letter or a digit.'));
    }
    return new Promise((resolve, reject) => {
        execFile(binary, ['init', name], { cwd: parent, timeout: TIMEOUT_MS, maxBuffer: MAX_OUTPUT, windowsHide: true }, (error, stdout, stderr) => {
            if (!error) {
                resolve(stdout);
                return;
            }
            reject(explain(binary, ['init', name], error, stderr));
        });
    });
}

module.exports = {
    CliError,
    PROJECT_NAME,
    SCHEMA,
    deleteRun,
    explain,
    initProject,
    listModels,
    listRuns,
    listTools,
    parseList,
    parseModels,
    parseProfile,
    parseShow,
    parseTools,
    profileDataset,
    run,
    showRun,
    toolState,
};
