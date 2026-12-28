// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * Two runs side by side: what each measured last, and what each was
 * started with. It says what differs and by how much. It does not say
 * which is better: whether lower or higher is good depends on the metric.
 */

const format = require('./format');

/**
 * @typedef {{name: string, a: string, b: string, change: string}} MetricRow
 * @typedef {{name: string, a: string, b: string, differs: boolean}} SettingRow
 */

/**
 * The change from a to b in percent of a, signed. Empty when there is no
 * sensible answer: a value is missing, or a is zero.
 * @param {number | undefined} a
 * @param {number | undefined} b
 */
function change(a, b) {
    if (typeof a !== 'number' || typeof b !== 'number' || !Number.isFinite(a) || !Number.isFinite(b)) {
        return '';
    }
    if (a === b) {
        return 'same';
    }
    if (a === 0) {
        return '';
    }
    const percent = ((b - a) / Math.abs(a)) * 100;
    const size = Math.abs(percent);
    const shown = size >= 100 ? size.toFixed(0) : size >= 10 ? size.toFixed(1) : size.toFixed(2);
    return `${percent > 0 ? '+' : '-'}${shown}%`;
}

/**
 * @param {Record<string, number>} a
 * @param {Record<string, number>} b
 * @returns {MetricRow[]}
 */
function metricRows(a, b) {
    const names = [...new Set([...Object.keys(a), ...Object.keys(b)])]
        .filter((name) => !format.AXES.has(name))
        .sort();
    return names.map((name) => ({
        name,
        a: name in a ? format.number(a[name]) : '',
        b: name in b ? format.number(b[name]) : '',
        change: change(a[name], b[name]),
    }));
}

/**
 * A setting as text. Text values are shown as they were typed, without
 * quotes.
 * @param {unknown} value
 */
function settingText(value) {
    if (value === undefined) {
        return '';
    }
    if (typeof value === 'string') {
        return value;
    }
    if (typeof value === 'number') {
        return format.number(value);
    }
    return JSON.stringify(value);
}

/**
 * Settings of both runs, the ones that differ first.
 * @param {Record<string, unknown>} a
 * @param {Record<string, unknown>} b
 * @returns {SettingRow[]}
 */
function settingRows(a, b) {
    const names = [...new Set([...Object.keys(a), ...Object.keys(b)])].sort();
    const rows = names.map((name) => {
        const left = settingText(a[name]);
        const right = settingText(b[name]);
        return { name, a: left, b: right, differs: left !== right };
    });
    return [...rows.filter((row) => row.differs), ...rows.filter((row) => !row.differs)];
}

module.exports = { change, metricRows, settingRows, settingText };
