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
 * @property {string | null} note what its owner wrote about the run
 * @property {string[]} tags
 * @property {Usage | null} usage what it used of the machine, or null for a run that was not looked at
 * @property {RunMachine | null} machine the machine it ran on over SSH, or null for a run on this computer
 */

/**
 * The machine a run ran on.
 * @typedef {Object} RunMachine
 * @property {string} name its name in ~/.ssh/config
 * @property {string} address
 * @property {string} folder the copy of the folder there, which its files are in
 * @property {string | null} kexLabel the key exchange of its connection, in words
 * @property {boolean | null} postQuantum
 */

/**
 * What a run used of the machine: means and peaks of the looks zernel took
 * while it ran. A figure that could not be read is null, never zero.
 * @typedef {Object} Usage
 * @property {number} samples how many looks the figures are from
 * @property {number | null} cpuMean percent of one processor core
 * @property {number | null} cpuPeak
 * @property {number | null} rssPeakMib memory held in RAM
 * @property {{count: number, utilMean: number | null, utilPeak: number | null, memPeakMib: number | null, runMemPeakMib: number | null} | null} gpu null where no NVIDIA GPU was seen
 */

/**
 * One look at what a run was using.
 * @typedef {Object} UsagePoint
 * @property {number} t seconds since the run started
 * @property {number | null} cpu
 * @property {number | null} rssMib
 * @property {number | null} gpuUtil how busy the GPUs were, the mean over them
 * @property {number | null} gpuMemRunMib GPU memory held by the processes of the run
 */

/**
 * A file a run wrote in the folder it was started in.
 * @typedef {Object} OutputFile
 * @property {string} path from that folder
 * @property {number} sizeBytes
 * @property {string} writtenAt
 * @property {boolean} checkpoint true when its name ends as model weights do
 * @property {boolean | null} here for a file on a machine: whether a copy is in the folder here; null for a run on this computer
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
 * @property {string | null} cwd the folder the run was started in
 * @property {string | null} scriptSha256
 * @property {{truncated: boolean, files: OutputFile[], machine: string | null} | null} outputs null for a run whose folder was not looked through; machine is where the files are, for a run on one
 * @property {UsagePoint[]} usageSeries
 */

/**
 * Who a signature names. Not a finding: zernel checks nothing for a list.
 * @typedef {Object} SignatureNote
 * @property {string} algorithm
 * @property {string} keyId
 * @property {string | null} keyName the name of that key in the key store, when it is there
 * @property {boolean} ownKey a key of the user's own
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
 * @property {SignatureNote | null} signature
 * @property {string | null} runId the run that wrote it, as noted when it was saved
 */

/**
 * Whether this machine can sign, and with what.
 * @typedef {Object} Signing
 * @property {boolean | null} available null when zernel is too old to say
 * @property {string[]} keys the names of the user's own keys
 */

/**
 * The run a model came from, as stated when it was saved.
 * @typedef {Object} RunOrigin
 * @property {string} id
 * @property {string} name
 * @property {'named' | 'found'} link how the run was tied to the model
 * @property {string} state
 * @property {string} startedAt
 * @property {string | null} finishedAt
 * @property {number | null} durationSecs
 * @property {string | null} script
 * @property {string | null} scriptSha256
 * @property {string | null} gitCommit
 * @property {boolean | null} gitDirty
 * @property {Record<string, unknown>} settings
 * @property {Record<string, number>} metrics
 */

/**
 * @typedef {Object} Origin
 * @property {string} tool the program that wrote the statement
 * @property {string} model
 * @property {string} savedAt
 * @property {RunOrigin | null} run
 */

/**
 * What `zernel model verify` found.
 * @typedef {Object} ModelCheck
 * @property {string} model
 * @property {string} path
 * @property {'valid' | 'changed' | 'invalid' | 'unknown_signer' | 'unsigned' | 'unavailable'} state
 * @property {string} message the finding in one sentence
 * @property {string[]} problems for changed: what differs from what was signed
 * @property {{algorithm: string, keyId: string, keyName: string | null, ownKey: boolean, signedAt: string | null, files: number | null} | null} signature
 * @property {Origin | null} origin
 * @property {boolean} originSigned true when the origin is the one the signature covers
 * @property {boolean | null} runKnownHere whether that run is in the records of this machine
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
 * A page of the rows of a data file.
 * @typedef {Object} RowsPage
 * @property {string} format csv, tsv, jsonl or parquet
 * @property {string[]} columns
 * @property {number} from the first row of the page, counted from 0
 * @property {(string | null)[][]} rows one value for each column, null where the row has none
 * @property {number | null} total the rows of the file, when zernel knows it
 * @property {boolean} more whether there are rows after the page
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
        note: text(r.note),
        // A tag goes on a command line, so only plain ones are taken.
        tags: Array.isArray(r.tags) ? r.tags.filter((tag) => typeof tag === 'string' && RUN_TAG.test(tag)) : [],
        usage: toUsage(r.usage),
        machine: toRunMachine(r.machine),
    };
}

/**
 * @param {unknown} raw the `machine` of a run
 * @returns {RunMachine | null}
 */
function toRunMachine(raw) {
    if (raw === null || typeof raw !== 'object') {
        return null;
    }
    const m = /** @type {Record<string, unknown>} */ (raw);
    const name = text(m.name);
    if (!name || !MACHINE_NAME.test(name)) {
        return null;
    }
    return {
        name,
        address: text(m.address) ?? '',
        folder: text(m.folder) ?? '',
        kexLabel: text(m.kex_label),
        postQuantum: typeof m.post_quantum === 'boolean' ? m.post_quantum : null,
    };
}

/**
 * @param {unknown} raw
 * @returns {Usage | null}
 */
function toUsage(raw) {
    if (raw === null || typeof raw !== 'object') {
        return null;
    }
    const u = /** @type {Record<string, unknown>} */ (raw);
    const samples = finite(u.samples);
    if (samples === null || samples < 1) {
        return null;
    }
    /** @type {Usage['gpu']} */
    let gpu = null;
    if (u.gpu !== null && typeof u.gpu === 'object') {
        const g = /** @type {Record<string, unknown>} */ (u.gpu);
        gpu = {
            count: finite(g.count) ?? 0,
            utilMean: finite(g.util_mean),
            utilPeak: finite(g.util_peak),
            memPeakMib: finite(g.mem_peak_mib),
            runMemPeakMib: finite(g.run_mem_peak_mib),
        };
    }
    return { samples, cpuMean: finite(u.cpu_mean), cpuPeak: finite(u.cpu_peak), rssPeakMib: finite(u.rss_peak_mib), gpu };
}

/**
 * @param {unknown} raw the `usage_series` of a run
 * @returns {UsagePoint[]}
 */
function toUsageSeries(raw) {
    /** @type {UsagePoint[]} */
    const points = [];
    for (const item of Array.isArray(raw) ? raw : []) {
        if (item === null || typeof item !== 'object') {
            continue;
        }
        const p = /** @type {Record<string, unknown>} */ (item);
        const t = finite(p.t);
        if (t === null) {
            continue;
        }
        const busy = (Array.isArray(p.gpus) ? p.gpus : [])
            .map((gpu) => (gpu !== null && typeof gpu === 'object' ? finite(/** @type {Record<string, unknown>} */ (gpu).util) : null))
            .filter((util) => util !== null);
        points.push({
            t,
            cpu: finite(p.cpu),
            rssMib: finite(p.rss_mib),
            gpuUtil: busy.length > 0 ? busy.reduce((sum, util) => sum + util, 0) / busy.length : null,
            gpuMemRunMib: finite(p.gpu_mem_run_mib),
        });
    }
    return points;
}

/**
 * @param {unknown} raw the `outputs` of a run
 * @returns {RunDetail['outputs']}
 */
function toOutputs(raw) {
    if (raw === null || typeof raw !== 'object' || !Array.isArray(/** @type {Record<string, unknown>} */ (raw).files)) {
        return null;
    }
    const o = /** @type {{truncated?: unknown, files: unknown[]}} */ (raw);
    /** @type {OutputFile[]} */
    const files = [];
    for (const item of o.files) {
        if (item === null || typeof item !== 'object') {
            continue;
        }
        const f = /** @type {Record<string, unknown>} */ (item);
        const path = text(f.path);
        // A path from the folder of the run, and nothing that leads out of it.
        if (!path || path.startsWith('/') || path.split('/').includes('..')) {
            continue;
        }
        files.push({
            path,
            sizeBytes: finite(f.size_bytes) ?? 0,
            writtenAt: text(f.written_at) ?? '',
            checkpoint: f.checkpoint === true,
            here: typeof f.here === 'boolean' ? f.here : null,
        });
    }
    const machine = text(/** @type {Record<string, unknown>} */ (raw).machine);
    return { truncated: o.truncated === true, files, machine: machine && MACHINE_NAME.test(machine) ? machine : null };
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
        cwd: text(json.cwd),
        scriptSha256: text(json.script_sha256),
        outputs: toOutputs(json.outputs),
        usageSeries: toUsageSeries(json.usage_series),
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
            signature: toSignatureNote(m.signature),
            runId: toOrigin(m.origin)?.run?.id ?? null,
        });
    }
    return models;
}

/**
 * @param {unknown} raw
 * @returns {SignatureNote | null}
 */
function toSignatureNote(raw) {
    if (raw === null || typeof raw !== 'object') {
        return null;
    }
    const r = /** @type {Record<string, unknown>} */ (raw);
    const keyId = text(r.key_id);
    if (!keyId) {
        return null;
    }
    return { algorithm: text(r.algorithm) ?? '', keyId, keyName: text(r.key_name), ownKey: r.own_key === true };
}

/**
 * @param {unknown} raw
 * @returns {Origin | null}
 */
function toOrigin(raw) {
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
        return null;
    }
    const o = /** @type {Record<string, unknown>} */ (raw);
    /** @type {RunOrigin | null} */
    let run = null;
    if (o.run !== null && typeof o.run === 'object' && !Array.isArray(o.run)) {
        const r = /** @type {Record<string, unknown>} */ (o.run);
        const id = text(r.id);
        // A run id goes into a command, so only ids as zernel makes them are taken.
        if (id && RUN_ID.test(id)) {
            const settings = r.settings;
            run = {
                id,
                name: text(r.name) ?? id,
                link: r.link === 'named' ? 'named' : 'found',
                state: text(r.state) ?? '',
                startedAt: text(r.started_at) ?? '',
                finishedAt: text(r.finished_at),
                durationSecs: finite(r.duration_secs),
                script: text(r.script),
                scriptSha256: text(r.script_sha256),
                gitCommit: text(r.git_commit),
                gitDirty: typeof r.git_dirty === 'boolean' ? r.git_dirty : null,
                settings: settings !== null && typeof settings === 'object' && !Array.isArray(settings) ? /** @type {Record<string, unknown>} */ (settings) : {},
                metrics: numbers(r.metrics),
            };
        }
    }
    return { tool: text(o.tool) ?? '', model: text(o.model) ?? '', savedAt: text(o.saved_at) ?? '', run };
}

/**
 * @param {string} output what `zernel model list --json` printed
 * @returns {Signing}
 */
function parseSigning(output) {
    const json = parseEnvelope(output, 'the list of models');
    const raw = json.signing;
    if (raw === null || typeof raw !== 'object') {
        return { available: null, keys: [] };
    }
    const s = /** @type {Record<string, unknown>} */ (raw);
    return {
        available: typeof s.available === 'boolean' ? s.available : null,
        keys: Array.isArray(s.keys) ? s.keys.filter((key) => typeof key === 'string') : [],
    };
}

const CHECK_STATES = Object.freeze(['valid', 'changed', 'invalid', 'unknown_signer', 'unsigned', 'unavailable']);

/**
 * @param {string} output what `zernel model verify <model> --json` printed
 * @returns {ModelCheck}
 */
function parseCheck(output) {
    const json = parseEnvelope(output, 'the check of a model');
    const state = text(json.state);
    if (!state || !CHECK_STATES.includes(state)) {
        throw new CliError('format', 'The answer of zernel does not say what the check of the model found.');
    }
    /** @type {ModelCheck['signature']} */
    let signature = null;
    const note = toSignatureNote(json.signature);
    if (note) {
        const raw = /** @type {Record<string, unknown>} */ (json.signature);
        signature = { ...note, signedAt: text(raw.signed_at), files: finite(raw.files) };
    }
    return {
        model: text(json.model) ?? '',
        path: text(json.path) ?? '',
        state: /** @type {ModelCheck['state']} */ (state),
        message: text(json.message) ?? '',
        problems: Array.isArray(json.problems) ? json.problems.filter((problem) => typeof problem === 'string') : [],
        signature,
        origin: toOrigin(json.origin),
        originSigned: json.origin_signed === true,
        runKnownHere: typeof json.run_known_here === 'boolean' ? json.run_known_here : null,
    };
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
 * @param {string} output what `zernel data rows <file> --json` printed
 * @returns {RowsPage}
 */
function parseRows(output) {
    const json = parseEnvelope(output, 'the rows of a dataset');
    if (!Array.isArray(json.columns) || !Array.isArray(json.rows)) {
        throw new CliError('format', 'The answer of zernel has no rows.');
    }
    const columns = json.columns.map((name) => (typeof name === 'string' ? name : String(name ?? '')));
    /** @type {(string | null)[][]} */
    const rows = [];
    for (const raw of json.rows) {
        if (!Array.isArray(raw)) {
            continue;
        }
        // One value for each column, whatever the row held.
        rows.push(columns.map((_, i) => (typeof raw[i] === 'string' ? raw[i] : raw[i] === null || raw[i] === undefined ? null : String(raw[i]))));
    }
    const total = finite(json.total);
    return {
        format: text(json.format) ?? '',
        columns,
        from: Math.max(0, finite(json.from) ?? 0),
        rows,
        total: total !== null && total >= 0 ? total : null,
        more: json.more === true,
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
 * A page of the rows of a data file. A page far down a large CSV file is
 * found by reading the file up to it, so this waits as long as a summary.
 * @param {string} binary
 * @param {string} file
 * @param {number} from the first row, counted from 0
 * @param {number} count
 */
async function readRows(binary, file, from, count) {
    const start = Number.isSafeInteger(from) && from >= 0 ? from : 0;
    const size = Number.isSafeInteger(count) && count > 0 ? Math.min(count, 1000) : 100;
    return parseRows(await run(binary, ['data', 'rows', file, '--json', '--from', String(start), '--count', String(size)], 180000));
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
 * The saved models, and whether this machine can sign them.
 * @param {string} binary
 * @returns {Promise<{models: Model[], signing: Signing}>}
 */
async function readModels(binary) {
    const output = await run(binary, ['model', 'list', '--json']);
    return { models: parseModels(output), signing: parseSigning(output) };
}

/** A run id as zernel makes them. */
const RUN_ID = /^exp-[A-Za-z0-9-]{1,60}$/;
/** A model name, and a tag, as `zernel model save` takes them. */
const MODEL_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const MODEL_TAG = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
/** Reading a large model through takes a while. */
const MODEL_TIMEOUT_MS = 30 * 60 * 1000;

/**
 * `name:tag`, if both are names zernel takes. Nothing else is ever put on
 * a command line as a model.
 * @param {{name: string, tag: string}} model
 * @returns {string | null}
 */
function modelLabel(model) {
    const plain = (/** @type {string} */ part) => !part.includes('..');
    return MODEL_NAME.test(model.name) && MODEL_TAG.test(model.tag) && plain(model.name) && plain(model.tag) ? `${model.name}:${model.tag}` : null;
}

/**
 * Runs the command in a folder and gives what it printed.
 * @param {string} binary
 * @param {string[]} args
 * @param {string | undefined} cwd
 * @param {number} timeoutMs
 * @returns {Promise<string>}
 */
function runIn(binary, args, cwd, timeoutMs) {
    return new Promise((resolve, reject) => {
        execFile(binary, args, { cwd, timeout: timeoutMs, maxBuffer: MAX_OUTPUT, windowsHide: true }, (error, stdout, stderr) => {
            if (!error) {
                resolve(stdout);
                return;
            }
            reject(explain(binary, args, error, stderr, timeoutMs));
        });
    });
}

/**
 * Checks the signature of a saved model. zernel reads every file of it.
 * @param {string} binary
 * @param {string} label name:tag
 * @returns {Promise<ModelCheck>}
 */
function verifyModel(binary, label) {
    const args = ['model', 'verify', label, '--json'];
    return new Promise((resolve, reject) => {
        execFile(binary, args, { timeout: MODEL_TIMEOUT_MS, maxBuffer: MAX_OUTPUT, windowsHide: true }, (error, stdout, stderr) => {
            // zernel exits with 1 for every finding but a valid signature,
            // and says on its output which finding it is all the same.
            const found = !error || (typeof error.code === 'number' && String(stdout).trimStart().startsWith('{'));
            if (!found) {
                reject(explain(binary, args, /** @type {import('node:child_process').ExecFileException} */ (error), stderr, MODEL_TIMEOUT_MS));
                return;
            }
            try {
                resolve(parseCheck(stdout));
            } catch (problem) {
                reject(problem);
            }
        });
    });
}

/** The name of a key in the key store of zernel. */
const KEY_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

/**
 * Signs a saved model with a key of the user's own.
 * @param {string} binary
 * @param {string} label name:tag
 * @param {string} key the name of the key
 */
function signModel(binary, label, key) {
    if (!KEY_NAME.test(key)) {
        return Promise.reject(new CliError('failed', 'The name of the key is not one zernel takes.'));
    }
    return runIn(binary, ['model', 'sign', label, '--key', key], undefined, MODEL_TIMEOUT_MS);
}

/**
 * Makes the user's signing key `default`.
 * @param {string} binary
 */
function makeKey(binary) {
    return runIn(binary, ['pqc', 'keygen'], undefined, 60000);
}

/**
 * Keeps a checkpoint as a model. zernel looks for the run that wrote it,
 * and signs it when the user has a key.
 * @param {string} binary
 * @param {string} cwd the folder to run in: the project, so that its commit is noted
 * @param {string} source the checkpoint file or folder
 * @param {string} name
 * @param {string} tag
 * @returns {Promise<string>} what zernel printed
 */
function saveModel(binary, cwd, source, name, tag) {
    if (modelLabel({ name, tag }) === null) {
        return Promise.reject(new CliError('failed', 'A model name and a tag are letters, digits, dots, dashes and underscores, and start with a letter or a digit.'));
    }
    return runIn(binary, ['model', 'save', source, '--name', name, '--tag', tag], cwd, MODEL_TIMEOUT_MS);
}

/**
 * @param {string} binary
 * @param {string} id
 */
async function deleteRun(binary, id) {
    await run(binary, ['exp', 'delete', id]);
}

/** A tag of a run, as `zernel exp tag` takes them. */
const RUN_TAG = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/;
/** The longest note `zernel exp note` takes, in characters. */
const NOTE_MAX = 2000;

/**
 * Writes the note of a run, or takes it away when the text is empty.
 * @param {string} binary
 * @param {string} id
 * @param {string} note
 */
async function setNote(binary, id, note) {
    if (!RUN_ID.test(id)) {
        throw new CliError('failed', 'That is not the id of a run.');
    }
    const words = note.trim();
    // After "--" the text is taken as it is, also when it begins with a dash.
    await run(binary, words === '' ? ['exp', 'note', id, '--clear'] : ['exp', 'note', id, '--', words]);
}

/**
 * Gives a run tags, or takes tags off it.
 * @param {string} binary
 * @param {string} id
 * @param {'tag' | 'untag'} what
 * @param {string[]} tags
 */
async function tagRun(binary, id, what, tags) {
    if (!RUN_ID.test(id)) {
        throw new CliError('failed', 'That is not the id of a run.');
    }
    if (tags.length === 0 || !tags.every((tag) => RUN_TAG.test(tag))) {
        throw new CliError('failed', 'A tag is up to 32 letters, digits, dots, dashes and underscores, and starts with a letter or a digit.');
    }
    await run(binary, ['exp', what === 'untag' ? 'untag' : 'tag', id, ...tags]);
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

// ------------------------------------------------------------- machines

/**
 * A machine of ~/.ssh/config, with what the last check found there.
 * @typedef {Object} Machine
 * @property {string} name
 * @property {string | null} address user@host, with the port when it is not 22
 * @property {string} python the Python runs there start with
 * @property {MachineCheck | null} checked null before the first check
 * @property {string | null} kexLabel the key exchange of the last check, in words
 * @property {boolean | null} postQuantum
 *
 * @typedef {Object} MachineCheck
 * @property {string | null} at
 * @property {boolean} reachable
 * @property {string | null} problem why it cannot be used, in words, when it cannot
 * @property {string | null} problemCode unknown-host-key, changed-host-key, login-refused, unreachable or other
 * @property {string | null} hostKey
 * @property {string | null} os
 * @property {string | null} pythonVersion
 * @property {boolean} pythonMissing
 * @property {boolean} rsync
 * @property {number | null} cpus
 * @property {number | null} memoryMib
 * @property {string[]} gpus
 *
 * @typedef {Object} HostKey
 * @property {string} name
 * @property {string} address
 * @property {boolean} known true when ssh knows a key for it already
 * @property {string} fingerprint SHA256:...
 * @property {string} kind ED25519, ECDSA or RSA
 */

/** A machine name is what zernel and ssh take as one: never an option. */
const MACHINE_NAME = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$/;
/** A host name or an address. */
const MACHINE_HOST = /^[A-Za-z0-9_[\]:][A-Za-z0-9._:[\]-]{0,252}$/;
const MACHINE_USER = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$/;
const FINGERPRINT = /^SHA256:[A-Za-z0-9+/=]{20,}$/;
const PYTHON_PATH = /^[A-Za-z0-9_.~/+][A-Za-z0-9_.~/+-]{0,255}$/;
/** A check logs in and looks around: it may take a while. */
const MACHINE_TIMEOUT_MS = 120000;

/**
 * @param {unknown} raw
 * @returns {MachineCheck | null}
 */
function toMachineCheck(raw) {
    if (raw === null || typeof raw !== 'object') {
        return null;
    }
    const c = /** @type {Record<string, unknown>} */ (raw);
    return {
        at: text(c.at),
        reachable: c.reachable === true,
        problem: text(c.problem),
        problemCode: text(c.problem_code),
        hostKey: text(c.host_key),
        os: text(c.os) ?? text(c.system),
        pythonVersion: text(c.python_version),
        pythonMissing: c.python_missing === true,
        rsync: c.rsync === true,
        cpus: finite(c.cpus),
        memoryMib: finite(c.memory_mib),
        gpus: Array.isArray(c.gpus) ? c.gpus.filter((g) => typeof g === 'string') : [],
    };
}

/**
 * @param {unknown} raw
 * @returns {Machine | null}
 */
function toMachine(raw) {
    if (raw === null || typeof raw !== 'object') {
        return null;
    }
    const m = /** @type {Record<string, unknown>} */ (raw);
    const name = text(m.name);
    if (!name || !MACHINE_NAME.test(name)) {
        return null;
    }
    return {
        name,
        address: text(m.address),
        python: text(m.python) ?? 'python3',
        checked: toMachineCheck(m.checked),
        kexLabel: text(m.kex_label),
        postQuantum: typeof m.post_quantum === 'boolean' ? m.post_quantum : null,
    };
}

/**
 * @param {string} output what `zernel machine list --json` printed
 * @returns {Machine[]}
 */
function parseMachines(output) {
    const json = parseEnvelope(output, 'the list of machines');
    if (!Array.isArray(json.machines)) {
        throw new CliError('format', 'The answer of zernel has no list of machines.');
    }
    return json.machines.map(toMachine).filter((machine) => machine !== null);
}

/**
 * @param {string} output what `zernel machine check --json` printed
 * @returns {Machine}
 */
function parseMachineCheck(output) {
    const machine = toMachine(parseEnvelope(output, 'the check of a machine').machine);
    if (!machine) {
        throw new CliError('format', 'The answer of zernel has no machine in it.');
    }
    return machine;
}

/**
 * @param {string} output what `zernel machine host-key --json` printed
 * @returns {HostKey}
 */
function parseHostKey(output) {
    const json = parseEnvelope(output, 'the host key of a machine');
    const h = json.host_key !== null && typeof json.host_key === 'object' ? /** @type {Record<string, unknown>} */ (json.host_key) : {};
    const key = h.key !== null && typeof h.key === 'object' ? /** @type {Record<string, unknown>} */ (h.key) : {};
    const fingerprint = text(key.fingerprint);
    const name = text(h.name);
    if (!fingerprint || !FINGERPRINT.test(fingerprint) || !name) {
        throw new CliError('format', 'The answer of zernel has no fingerprint in it.');
    }
    return { name, address: text(h.address) ?? name, known: h.known === true, fingerprint, kind: text(key.kind) ?? '' };
}

/** @param {string} binary */
async function listMachines(binary) {
    return parseMachines(await run(binary, ['machine', 'list', '--json'], 30000));
}

/**
 * @param {string} binary
 * @param {string} name
 */
async function checkMachine(binary, name) {
    if (!MACHINE_NAME.test(name)) {
        throw new CliError('failed', `Not a machine name: ${name}`);
    }
    return parseMachineCheck(await run(binary, ['machine', 'check', name, '--json'], MACHINE_TIMEOUT_MS));
}

/**
 * The key a machine offers, without logging in or trusting it.
 * @param {string} binary
 * @param {string} name
 */
async function readHostKey(binary, name) {
    if (!MACHINE_NAME.test(name)) {
        throw new CliError('failed', `Not a machine name: ${name}`);
    }
    return parseHostKey(await run(binary, ['machine', 'host-key', name, '--json'], MACHINE_TIMEOUT_MS));
}

/**
 * @param {string} binary
 * @param {string} name
 * @param {string} fingerprint the one the person was shown and accepted
 */
async function trustHostKey(binary, name, fingerprint) {
    if (!MACHINE_NAME.test(name) || !FINGERPRINT.test(fingerprint)) {
        throw new CliError('failed', 'Not a machine name and a fingerprint.');
    }
    await run(binary, ['machine', 'trust', name, '--fingerprint', fingerprint, '--json'], MACHINE_TIMEOUT_MS);
}

/**
 * Adds a machine to ~/.ssh/config.
 * @param {string} binary
 * @param {{name: string, host: string, user?: string, port?: number}} machine
 */
async function addMachine(binary, machine) {
    const problem = machineProblem(machine);
    if (problem) {
        throw new CliError('failed', problem);
    }
    const args = ['machine', 'add', machine.name, '--host', machine.host];
    if (machine.user) {
        args.push('--user', machine.user);
    }
    if (machine.port !== undefined) {
        args.push('--port', String(machine.port));
    }
    await run(binary, [...args, '--json']);
}

/**
 * What is wrong with a machine about to be added, or null.
 * @param {{name: string, host: string, user?: string, port?: number}} machine
 */
function machineProblem(machine) {
    if (!MACHINE_NAME.test(machine.name)) {
        return 'A machine name is letters, digits, dots, dashes and underscores, and does not start with a dot or a dash.';
    }
    if (!MACHINE_HOST.test(machine.host)) {
        return 'A host is a name such as gpu.example.org or an address such as 10.0.0.5.';
    }
    if (machine.user !== undefined && !MACHINE_USER.test(machine.user)) {
        return 'A user name is letters, digits, dots, dashes and underscores.';
    }
    if (machine.port !== undefined && (!Number.isInteger(machine.port) || machine.port < 1 || machine.port > 65535)) {
        return 'A port is a number from 1 to 65535.';
    }
    return null;
}

/**
 * @param {string} binary
 * @param {string} name
 * @param {string} python a command or a path there
 */
async function setMachinePython(binary, name, python) {
    if (!MACHINE_NAME.test(name) || !PYTHON_PATH.test(python)) {
        throw new CliError('failed', 'A Python is a command such as python3 or a path such as ~/venvs/train/bin/python.');
    }
    await run(binary, ['machine', 'set', name, '--python', python]);
}

/**
 * The arguments that run a script on a machine, or here when `machine` is null.
 * @param {string | null} machine
 * @param {string} script
 * @param {string[]} scriptArgs
 */
function runArgs(machine, script, scriptArgs) {
    if (machine === null) {
        return ['run', script, ...scriptArgs];
    }
    if (!MACHINE_NAME.test(machine)) {
        throw new CliError('failed', `Not a machine name: ${machine}`);
    }
    return ['run', '--on', machine, script, ...scriptArgs];
}

/**
 * The arguments that fetch a file a run wrote on its machine. Only a path
 * inside its folder.
 * @param {string} id
 * @param {string} file
 */
function fetchArgs(id, file) {
    if (!RUN_ID.test(id) || file === '' || file.startsWith('/') || file.split('/').some((part) => part === '..' || part === '.' || part === '') || file.includes('\n')) {
        throw new CliError('failed', `Not a file of a run: ${file}`);
    }
    return ['exp', 'fetch', id, file];
}

module.exports = {
    CliError,
    MACHINE_NAME,
    addMachine,
    checkMachine,
    fetchArgs,
    listMachines,
    machineProblem,
    parseHostKey,
    parseMachineCheck,
    parseMachines,
    readHostKey,
    runArgs,
    setMachinePython,
    trustHostKey,
    MODEL_NAME,
    MODEL_TAG,
    NOTE_MAX,
    PROJECT_NAME,
    RUN_TAG,
    SCHEMA,
    deleteRun,
    explain,
    initProject,
    listModels,
    listRuns,
    listTools,
    makeKey,
    modelLabel,
    parseCheck,
    parseList,
    parseModels,
    parseProfile,
    parseRows,
    parseShow,
    parseSigning,
    parseTools,
    profileDataset,
    readModels,
    readRows,
    run,
    saveModel,
    setNote,
    showRun,
    signModel,
    tagRun,
    toolState,
    verifyModel,
};
