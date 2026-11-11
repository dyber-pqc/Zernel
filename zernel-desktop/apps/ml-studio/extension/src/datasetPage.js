// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * What the page of a dataset says, worked out from the summary zernel
 * made (`zernel data profile <file> --json`). The reading and the counting
 * are done by zernel. This file only decides how to word them, and is
 * tested without an editor. The page itself (media/dataset.js) lays the
 * result out.
 */

const path = require('node:path');
const format = require('./format');

/**
 * @typedef {import('./cli').Dataset} Dataset
 * @typedef {import('./cli').DatasetColumn} DatasetColumn
 *
 * @typedef {{value: string, count: string, share: number, shareText: string}} Bar
 *
 * @typedef {Object} DatasetPage
 * @property {string} title the name of the file
 * @property {string} folder where it is
 * @property {[string, string][]} facts label and value
 * @property {string[]} findings what is worth a look, as sentences
 * @property {string} findingsEmpty what to say when nothing is
 * @property {{name: string, kind: string, missing: string, distinct: string, values: string}[]} columns
 * @property {{name: string, bars: Bar[]}[]} counted columns whose every value is counted
 * @property {string | null} countedFirst the column to show the values of first
 * @property {{names: string[], rows: string[][], note: string}} preview
 */

const FORMATS = /** @type {Record<string, string>} */ ({ csv: 'CSV', tsv: 'TSV', jsonl: 'JSON Lines' });

/** @param {number} n */
function whole(n) {
    return Math.round(n).toLocaleString('en-US');
}

/**
 * A share as a percentage that never says 0% for something that is there.
 * @param {number} part
 * @param {number} of
 */
function share(part, of) {
    if (of <= 0 || part <= 0) {
        return '0%';
    }
    const percent = (part / of) * 100;
    if (percent < 0.1) {
        return 'under 0.1%';
    }
    return percent < 10 ? `${percent.toFixed(1)}%` : `${Math.round(percent)}%`;
}

/**
 * What a column holds, in a phrase.
 * @param {DatasetColumn} column
 */
function values(column) {
    if (column.kind === 'empty') {
        return 'nothing';
    }
    const parts = [];
    if (column.min !== null && column.max !== null) {
        parts.push(
            column.min === column.max
                ? `always ${format.number(column.min)}`
                : `${format.number(column.min)} to ${format.number(column.max)}`,
        );
        if (column.mean !== null && column.min !== column.max) {
            parts.push(`mean ${format.number(column.mean)}`);
        }
        if (column.stdDev !== null && column.stdDev > 0) {
            parts.push(`spread ${format.number(column.stdDev)}`);
        }
    }
    if (column.minLength !== null && column.maxLength !== null) {
        const length =
            column.minLength === column.maxLength
                ? `${whole(column.maxLength)} characters`
                : `${whole(column.minLength)} to ${whole(column.maxLength)} characters`;
        // In a column of numbers and text, the lengths are of the text only.
        parts.push(parts.length > 0 ? `and text of ${length}` : length);
    }
    if (parts.length === 0 && column.top.length > 0) {
        parts.push(
            column.top
                .slice(0, 3)
                .map((entry) => `${entry.value} (${whole(entry.count)})`)
                .join(', '),
        );
    }
    return parts.join(', ');
}

/**
 * True when every different value of a column is among its most frequent
 * ones, so that its counts tell the whole story.
 * @param {DatasetColumn} column
 */
function fullyCounted(column) {
    return !column.distinctCapped && column.distinct >= 2 && column.distinct <= column.top.length;
}

/**
 * @param {Dataset} dataset
 * @returns {DatasetPage}
 */
function datasetPage(dataset) {
    const copies =
        dataset.duplicateRows === null
            ? 'not counted'
            : dataset.duplicateRows === 0
              ? 'none'
              : `${whole(dataset.duplicateRows)} (${share(dataset.duplicateRows, dataset.rows)})`;

    const counted = dataset.columns.filter(fullyCounted).map((column) => {
        const present = column.top.reduce((sum, entry) => sum + entry.count, 0);
        return {
            name: column.name,
            bars: column.top.map((entry) => ({
                value: entry.value === '' ? '(empty)' : entry.value,
                count: whole(entry.count),
                share: present > 0 ? entry.count / present : 0,
                shareText: share(entry.count, present),
            })),
        };
    });
    const first = counted.find((c) => c.name === dataset.labelColumn) ?? counted[0] ?? null;

    const shown = dataset.preview.length;
    return {
        title: path.basename(dataset.path),
        folder: path.dirname(dataset.path),
        facts: [
            ['Format', FORMATS[dataset.format] ?? dataset.format],
            ['Rows', whole(dataset.rows)],
            ['Columns', whole(dataset.columns.length)],
            ['Size', format.memory(dataset.sizeBytes)],
            ['Copies of rows', copies],
            ...(dataset.labelColumn ? /** @type {[string, string][]} */ ([['Labels appear to be in', dataset.labelColumn]]) : []),
        ],
        findings: dataset.findings.map((finding) => finding.message),
        findingsEmpty:
            dataset.rows === 0
                ? 'The file has no rows.'
                : 'Nothing stood out: no column is mostly empty or always the same, and no row is a copy of another.',
        columns: dataset.columns.map((column) => ({
            name: column.name,
            kind: column.kind,
            missing: column.missing === 0 ? 'none' : `${whole(column.missing)} (${share(column.missing, dataset.rows)})`,
            distinct: column.distinctCapped ? `${whole(column.distinct)} or more` : whole(column.distinct),
            values: values(column),
        })),
        counted,
        countedFirst: first ? first.name : null,
        preview: {
            names: dataset.columns.map((column) => column.name),
            rows: dataset.preview,
            note:
                shown === 0
                    ? ''
                    : shown >= dataset.rows
                      ? `All ${whole(dataset.rows)} rows.`
                      : `The first ${whole(shown)} of ${whole(dataset.rows)} rows.`,
        },
    };
}

module.exports = { datasetPage, share, values };
