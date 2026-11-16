// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * What the grid of rows of a dataset shows, worked out from a page of rows
 * zernel read (`zernel data rows <file> --json`). The reading is done by
 * zernel. This file decides the wording and which pages can be reached,
 * and is tested without an editor. The page (media/dataset.js) lays it out.
 *
 * The grid shows the rows as they are in the file. It does not order or
 * filter them: that needs the whole file read, and the summary above the
 * grid is where the whole file is read.
 */

/**
 * @typedef {import('./cli').RowsPage} RowsPage
 *
 * @typedef {Object} RowsGrid
 * @property {string[]} columns
 * @property {{number: string, cells: {text: string, missing: boolean}[]}[]} rows
 * @property {string} where which rows these are, in words
 * @property {number} from the first row of the page, counted from 0
 * @property {number | null} first where the first page starts, or null on it
 * @property {number | null} previous where the page before starts, or null
 * @property {number | null} next where the page after starts, or null
 * @property {number | null} last where the last page starts, or null when unknown or on it
 * @property {number | null} total the rows of the file, when known
 * @property {string} empty what to say when the page has no rows
 * @property {string} note
 */

/** Rows on a page of the grid. */
const PAGE_ROWS = 100;

/** @param {number} n */
function whole(n) {
    return Math.round(n).toLocaleString('en-US');
}

/**
 * @param {RowsPage} page
 * @param {number | null} knownTotal the rows of the file as the summary counted them, if it is done
 * @param {number} [size] rows on a page
 * @returns {RowsGrid}
 */
function rowsGrid(page, knownTotal, size = PAGE_ROWS) {
    const total =
        page.total !== null ? page.total : knownTotal !== null && Number.isFinite(knownTotal) && knownTotal >= 0 ? knownTotal : null;
    const from = page.from;
    const shown = page.rows.length;

    let where;
    if (shown === 0) {
        where = total === 0 ? 'No rows' : 'No rows here';
    } else if (shown === 1) {
        where = total !== null ? `Row ${whole(from + 1)} of ${whole(total)}` : `Row ${whole(from + 1)} of more`;
    } else if (total !== null) {
        where = `Rows ${whole(from + 1)} to ${whole(from + shown)} of ${whole(total)}`;
    } else {
        where = `Rows ${whole(from + 1)} to ${whole(from + shown)} of more`;
    }

    // The last page starts on a multiple of the page size, as paging from
    // the first would reach it.
    const lastStart = total !== null && total > 0 ? Math.floor((total - 1) / size) * size : null;
    const hasNext = page.more || (total !== null && from + shown < total);

    let empty = '';
    if (shown === 0) {
        if (total === 0) {
            empty = 'The file has no rows.';
        } else if (total !== null) {
            empty = `There is no row ${whole(from + 1)}: the file has ${whole(total)} rows.`;
        } else {
            empty = `There is no row ${whole(from + 1)}.`;
        }
    }

    return {
        columns: page.columns,
        rows: page.rows.map((row, i) => ({
            number: whole(from + i + 1),
            cells: page.columns.map((_, c) => {
                const value = row[c];
                return value === null || value === undefined ? { text: '', missing: true } : { text: value, missing: false };
            }),
        })),
        where,
        from,
        first: from > 0 ? 0 : null,
        previous: from > 0 ? Math.max(0, from - size) : null,
        next: hasNext ? from + shown : null,
        last: lastStart !== null && lastStart > from ? lastStart : null,
        total,
        empty,
        note:
            page.format === 'parquet'
                ? 'A Parquet file is read from the group of rows a page starts in.'
                : 'A page is found by reading the file from its start, so a page far down a large file takes a while.',
    };
}

module.exports = { PAGE_ROWS, rowsGrid };
