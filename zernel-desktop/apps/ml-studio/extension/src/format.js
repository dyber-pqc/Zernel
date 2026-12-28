// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * How things are worded. Nothing here touches the editor, so all of it is
 * tested with plain Node.
 */

const GIB = 1024 ** 3;
const MIB = 1024 ** 2;

/** @type {Record<string, string>} */
const STATE_LABELS = {
    running: 'Running',
    done: 'Done',
    failed: 'Failed',
    interrupted: 'Interrupted',
    queued: 'Queued',
    unfollowed: 'Not followed',
};

/**
 * The state of a run in words. A state this version does not know is shown
 * as it came, so a newer zernel never makes a run look finished or failed.
 * @param {string} state
 */
function stateLabel(state) {
    return STATE_LABELS[state] ?? state;
}

/**
 * @param {number | null | undefined} secs
 * @returns {string}
 */
function duration(secs) {
    if (secs === null || secs === undefined || !Number.isFinite(secs) || secs < 0) {
        return '';
    }
    if (secs < 60) {
        return `${secs < 10 ? secs.toFixed(1) : Math.round(secs)} s`;
    }
    const whole = Math.floor(secs);
    if (whole < 3600) {
        return `${Math.floor(whole / 60)} min ${whole % 60} s`;
    }
    const hours = Math.floor(whole / 3600);
    const minutes = Math.floor((whole % 3600) / 60);
    if (hours < 48) {
        return `${hours} h ${minutes} min`;
    }
    return `${Math.floor(hours / 24)} d ${hours % 24} h`;
}

/**
 * A metric or a setting, short enough for a list: four significant digits.
 * @param {unknown} value
 * @returns {string}
 */
function number(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
        return String(value);
    }
    if (Number.isInteger(value) && Math.abs(value) < 1e15) {
        return String(value);
    }
    return String(Number(value.toPrecision(4)));
}

/**
 * Memory in the units nvidia-smi uses (powers of 1024).
 * @param {number} bytes
 */
function memory(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) {
        return '';
    }
    if (bytes >= GIB) {
        return `${(bytes / GIB).toFixed(1)} GiB`;
    }
    if (bytes >= MIB) {
        return `${Math.round(bytes / MIB)} MiB`;
    }
    if (bytes >= 1024) {
        return `${Math.round(bytes / 1024)} KiB`;
    }
    return `${bytes} B`;
}

/**
 * When something happened, relative to now for the recent past and as a
 * date after that.
 * @param {string | null | undefined} iso
 * @param {Date} [now]
 */
function when(iso, now = new Date()) {
    if (!iso) {
        return '';
    }
    const then = new Date(iso);
    if (Number.isNaN(then.getTime())) {
        return '';
    }
    const secs = (now.getTime() - then.getTime()) / 1000;
    if (secs < 0) {
        return date(then);
    }
    if (secs < 60) {
        return 'just now';
    }
    if (secs < 3600) {
        return `${Math.floor(secs / 60)} min ago`;
    }
    if (secs < 86400) {
        return `${Math.floor(secs / 3600)} h ago`;
    }
    if (secs < 7 * 86400) {
        const days = Math.floor(secs / 86400);
        return days === 1 ? 'yesterday' : `${days} days ago`;
    }
    return date(then);
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/**
 * A date that reads the same in every locale: 10 Nov 2026.
 * @param {Date} d
 */
function date(d) {
    return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
}

/**
 * A date and time: 10 Nov 2026, 14:05.
 * @param {string | null | undefined} iso
 */
function dateTime(iso) {
    if (!iso) {
        return '';
    }
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) {
        return '';
    }
    const two = (/** @type {number} */ n) => String(n).padStart(2, '0');
    return `${date(d)}, ${two(d.getHours())}:${two(d.getMinutes())}`;
}

/**
 * The metric a list shows next to a run: loss when the script printed one,
 * otherwise the first of the others by name.
 * @param {Record<string, number>} metrics
 * @returns {[string, number] | null}
 */
function headlineMetric(metrics) {
    for (const name of ['loss', 'eval_loss', 'accuracy', 'perplexity']) {
        if (typeof metrics[name] === 'number') {
            return [name, metrics[name]];
        }
    }
    const rest = Object.keys(metrics)
        .filter((name) => !AXES.has(name) && typeof metrics[name] === 'number')
        .sort();
    return rest.length > 0 ? [rest[0], metrics[rest[0]]] : null;
}

/** Readings that say where a run is, not how it is doing. */
const AXES = new Set(['step', 'epoch']);

/**
 * The line of small text beside a run in the list.
 * @param {{state: string, metrics: Record<string, number>, duration_secs: number | null, created_at: string}} run
 * @param {Date} [now]
 */
function runDescription(run, now = new Date()) {
    const parts = [];
    if (run.state !== 'done') {
        parts.push(stateLabel(run.state));
    }
    const headline = headlineMetric(run.metrics);
    if (headline) {
        parts.push(`${headline[0]} ${number(headline[1])}`);
    }
    if (run.state === 'running') {
        const since = when(run.created_at, now);
        if (since) {
            parts.push(`started ${since}`);
        }
    } else {
        const took = duration(run.duration_secs);
        if (took) {
            parts.push(took);
        }
        const since = when(run.created_at, now);
        if (since) {
            parts.push(since);
        }
    }
    return parts.join(' · ');
}

module.exports = {
    AXES,
    date,
    dateTime,
    duration,
    headlineMetric,
    memory,
    number,
    runDescription,
    stateLabel,
    when,
};
