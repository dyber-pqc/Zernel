// Copyright (C) 2026 Dyber, Inc.
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const cli = require('../src/cli');
const { rowsGrid } = require('../src/rowsGrid');
const { DATASET_FILES, isDataFile } = (() => {
    // datasetsView.js needs the editor. Its list of endings is checked by
    // reading the file, as the editor would load it.
    const text = require('node:fs').readFileSync(require.resolve('../src/datasetsView.js'), 'utf8');
    const match = /const EXTENSIONS = \[([^\]]*)\]/.exec(text);
    const endings = match ? match[1].split(',').map((part) => part.trim().replace(/'/g, '')) : [];
    return { DATASET_FILES: endings, isDataFile: (/** @type {string} */ name) => endings.includes(name.split('.').pop()?.toLowerCase() ?? '') };
})();

/**
 * What `zernel data rows --json` prints.
 * @param {Record<string, unknown>} over
 */
function answer(over) {
    return JSON.stringify({ schema: 1, path: '/d/t.csv', format: 'csv', columns: ['id', 'text'], from: 0, rows: [], total: null, more: false, ...over });
}

/** @param {number} from @param {number} count */
function numbered(from, count) {
    return Array.from({ length: count }, (_, i) => [String(from + i), from + i === 3 ? null : `row ${from + i}`]);
}

test('a page of rows is read as zernel prints it', () => {
    const page = cli.parseRows(answer({ from: 20, rows: [['1', 'a'], ['2', null], ['3', 'c', 'extra'], ['4'], 'not a row'], total: 95, more: true }));
    assert.deepEqual(page, {
        format: 'csv',
        columns: ['id', 'text'],
        from: 20,
        // One value for each column, whatever a row held.
        rows: [
            ['1', 'a'],
            ['2', null],
            ['3', 'c'],
            ['4', null],
        ],
        total: 95,
        more: true,
    });
    assert.equal(cli.parseRows(answer({ total: 'many', from: -4 })).total, null);
    assert.equal(cli.parseRows(answer({ from: -4 })).from, 0);
});

test('an answer without rows is refused, not guessed at', () => {
    assert.throws(() => cli.parseRows(answer({ rows: 'none' })), (error) => error instanceof cli.CliError && error.kind === 'format');
    assert.throws(() => cli.parseRows(answer({ schema: 2 })), (error) => error instanceof cli.CliError && error.kind === 'format');
    assert.throws(() => cli.parseRows('id\ttext\n1\ta'), (error) => error instanceof cli.CliError && error.kind === 'format');
});

test('the first page of a file whose length is not known yet', () => {
    const grid = rowsGrid(cli.parseRows(answer({ rows: numbered(0, 100), more: true })), null, 100);
    assert.equal(grid.where, 'Rows 1 to 100 of more');
    assert.equal(grid.rows.length, 100);
    assert.equal(grid.rows[0].number, '1');
    assert.deepEqual(grid.rows[3].cells, [
        { text: '3', missing: false },
        { text: '', missing: true },
    ]);
    assert.equal(grid.first, null);
    assert.equal(grid.previous, null);
    assert.equal(grid.next, 100);
    assert.equal(grid.last, null, 'the last page is not known');
    assert.match(grid.note, /from its start/);
});

test('once the summary has counted the rows, the last page can be reached', () => {
    const page = cli.parseRows(answer({ rows: numbered(0, 100), more: true }));
    const grid = rowsGrid(page, 1234, 100);
    assert.equal(grid.where, 'Rows 1 to 100 of 1,234');
    assert.equal(grid.total, 1234);
    assert.equal(grid.last, 1200);
});

test('pages in the middle and at the end lead where they should', () => {
    const middle = rowsGrid(cli.parseRows(answer({ from: 250, rows: numbered(250, 100), total: 1000, more: true })), null, 100);
    assert.equal(middle.where, 'Rows 251 to 350 of 1,000');
    assert.equal(middle.rows[0].number, '251');
    assert.equal(middle.first, 0);
    assert.equal(middle.previous, 150);
    assert.equal(middle.next, 350);
    assert.equal(middle.last, 900);

    const near = rowsGrid(cli.parseRows(answer({ from: 40, rows: numbered(40, 100), total: 1000, more: true })), null, 100);
    assert.equal(near.previous, 0, 'never before the first row');

    const end = rowsGrid(cli.parseRows(answer({ from: 900, rows: numbered(900, 100), total: 1000, more: false })), null, 100);
    assert.equal(end.next, null);
    assert.equal(end.last, null, 'on the last page already');

    // The total zernel gives wins over a count from elsewhere.
    assert.equal(rowsGrid(cli.parseRows(answer({ rows: numbered(0, 10), total: 10 })), 99, 100).total, 10);
});

test('a page with no rows says why', () => {
    const none = rowsGrid(cli.parseRows(answer({ total: 0 })), null, 100);
    assert.equal(none.where, 'No rows');
    assert.equal(none.empty, 'The file has no rows.');
    const beyond = rowsGrid(cli.parseRows(answer({ from: 5000, total: 95 })), null, 100);
    assert.equal(beyond.empty, 'There is no row 5,001: the file has 95 rows.');
    assert.equal(beyond.last, null);
    assert.equal(beyond.first, 0);
});

test('a page of one row says so', () => {
    const one = rowsGrid(cli.parseRows(answer({ from: 24999, rows: numbered(24999, 1), total: 25000 })), null, 100);
    assert.equal(one.where, 'Row 25,000 of 25,000');
});

test('a Parquet file says it is entered where a page starts', () => {
    const grid = rowsGrid(cli.parseRows(answer({ format: 'parquet', rows: numbered(0, 5), total: 5 })), null, 100);
    assert.match(grid.note, /Parquet/);
    assert.equal(grid.where, 'Rows 1 to 5 of 5');
});

test('the grid says nothing that is not in the file, and no long dashes', () => {
    const all = JSON.stringify(rowsGrid(cli.parseRows(answer({ from: 100, rows: numbered(100, 3), total: 103 })), null, 100));
    assert.ok(!/[‒-―←-⇿]/.test(all), all);
});

test('Parquet files are in the Datasets list, and Power Query files are not', () => {
    assert.ok(DATASET_FILES.includes('parquet'), DATASET_FILES.join(' '));
    assert.ok(isDataFile('/d/train.parquet'));
    assert.ok(isDataFile('/d/TRAIN.PARQUET'));
    assert.ok(!isDataFile('/d/query.pq'));
});
