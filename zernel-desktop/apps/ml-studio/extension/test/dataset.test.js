// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const cli = require('../src/cli');
const { datasetPage, share, values } = require('../src/datasetPage');

/** What `zernel data profile reviews.csv --json` prints, shortened. */
const PROFILE = {
    schema: 1,
    path: '/home/u/work/data/reviews.csv',
    format: 'csv',
    size_bytes: 2048,
    rows: 1000,
    columns: [
        {
            name: 'text',
            kind: 'text',
            missing: 50,
            distinct: 10000,
            distinct_capped: true,
            min: null,
            max: null,
            mean: null,
            std_dev: null,
            min_length: 3,
            max_length: 480,
            top: [],
        },
        {
            name: 'stars',
            kind: 'integer',
            missing: 0,
            distinct: 5,
            distinct_capped: false,
            min: 1,
            max: 5,
            mean: 3.8125,
            std_dev: 1.2,
            min_length: null,
            max_length: null,
            top: [
                { value: '5', count: 400 },
                { value: '4', count: 300 },
                { value: '3', count: 150 },
                { value: '1', count: 100 },
                { value: '2', count: 50 },
            ],
        },
        {
            name: 'label',
            kind: 'text',
            missing: 0,
            distinct: 2,
            distinct_capped: false,
            min: null,
            max: null,
            mean: null,
            std_dev: null,
            min_length: 3,
            max_length: 3,
            top: [
                { value: 'pos', count: 950 },
                { value: 'neg', count: 50 },
            ],
        },
    ],
    duplicate_rows: 12,
    label_column: 'label',
    findings: [
        { kind: 'duplicates', column: null, message: '12 rows are an exact copy of an earlier row (1.2%).' },
        { kind: 'missing', column: 'text', message: 'Column "text" has no value in 50 of 1,000 rows (5.0%).' },
    ],
    preview: { rows: [['good', '5', 'pos'], ['bad', '1', 'neg']] },
};

test('the summary of a dataset is read as zernel prints it', () => {
    const dataset = cli.parseProfile(JSON.stringify(PROFILE));
    assert.equal(dataset.path, '/home/u/work/data/reviews.csv');
    assert.equal(dataset.rows, 1000);
    assert.equal(dataset.columns.length, 3);
    assert.equal(dataset.columns[0].distinctCapped, true);
    assert.equal(dataset.columns[1].stdDev, 1.2);
    assert.equal(dataset.columns[2].top[0].count, 950);
    assert.equal(dataset.duplicateRows, 12);
    assert.equal(dataset.labelColumn, 'label');
    assert.equal(dataset.findings.length, 2);
    assert.deepEqual(dataset.preview[1], ['bad', '1', 'neg']);
});

test('a summary with parts missing or of the wrong kind is still read', () => {
    const dataset = cli.parseProfile(
        JSON.stringify({ schema: 1, columns: [{ name: 'a', top: [null, { value: 3, count: 'many' }] }, 'nonsense'], findings: [{ message: 5 }, null], preview: { rows: [[1, null], 'x'] } }),
    );
    assert.equal(dataset.rows, 0);
    assert.equal(dataset.duplicateRows, null);
    assert.equal(dataset.columns.length, 1);
    assert.deepEqual(dataset.columns[0].top, [{ value: '3', count: 0 }]);
    assert.deepEqual(dataset.findings, []);
    assert.deepEqual(dataset.preview, [['1', '']]);
});

test('an answer without columns is refused', () => {
    assert.throws(() => cli.parseProfile('{"schema":1}'), (/** @type {any} */ e) => e.kind === 'format');
    assert.throws(() => cli.parseProfile('{"schema":9,"columns":[]}'), (/** @type {any} */ e) => /newer format/.test(e.message));
});

test('the page of a dataset words what zernel counted', () => {
    const page = datasetPage(cli.parseProfile(JSON.stringify(PROFILE)));
    assert.equal(page.title, 'reviews.csv');
    assert.deepEqual(page.facts, [
        ['Format', 'CSV'],
        ['Rows', '1,000'],
        ['Columns', '3'],
        ['Size', '2 KiB'],
        ['Copies of rows', '12 (1.2%)'],
        ['Labels appear to be in', 'label'],
    ]);
    assert.deepEqual(page.findings, PROFILE.findings.map((f) => f.message));
    assert.deepEqual(page.columns, [
        { name: 'text', kind: 'text', missing: '50 (5.0%)', distinct: '10,000 or more', values: '3 to 480 characters' },
        { name: 'stars', kind: 'integer', missing: 'none', distinct: '5', values: '1 to 5, mean 3.813, spread 1.2' },
        { name: 'label', kind: 'text', missing: 'none', distinct: '2', values: '3 characters' },
    ]);
    assert.equal(page.preview.note, 'The first 2 of 1,000 rows.');
    assert.deepEqual(page.preview.names, ['text', 'stars', 'label']);
});

test('values are counted only for columns whose every value is known', () => {
    const page = datasetPage(cli.parseProfile(JSON.stringify(PROFILE)));
    // "text" has too many different values to count them all.
    assert.deepEqual(page.counted.map((c) => c.name), ['stars', 'label']);
    // The column that looks like the labels is shown first.
    assert.equal(page.countedFirst, 'label');
    assert.deepEqual(page.counted[1].bars, [
        { value: 'pos', count: '950', share: 0.95, shareText: '95%' },
        { value: 'neg', count: '50', share: 0.05, shareText: '5.0%' },
    ]);
});

test('a column with more values than were counted is not offered as if complete', () => {
    const profile = structuredClone(PROFILE);
    profile.columns[1].distinct = 40; // only the 5 most frequent are in "top"
    const page = datasetPage(cli.parseProfile(JSON.stringify(profile)));
    assert.deepEqual(page.counted.map((c) => c.name), ['label']);
});

test('a file with nothing to remark on says so, and an empty one says that', () => {
    const clean = structuredClone(PROFILE);
    clean.findings = [];
    clean.duplicate_rows = 0;
    const page = datasetPage(cli.parseProfile(JSON.stringify(clean)));
    assert.match(page.findingsEmpty, /Nothing stood out/);
    assert.deepEqual(page.facts[4], ['Copies of rows', 'none']);

    const empty = datasetPage(cli.parseProfile(JSON.stringify({ schema: 1, path: '/x/e.csv', format: 'csv', rows: 0, columns: [], preview: { rows: [] } })));
    assert.equal(empty.findingsEmpty, 'The file has no rows.');
    assert.equal(empty.countedFirst, null);
    assert.equal(empty.preview.note, '');
});

test('rows too many to compare are said to be not counted, never none', () => {
    const big = structuredClone(PROFILE);
    /** @type {any} */ (big).duplicate_rows = null;
    assert.deepEqual(datasetPage(cli.parseProfile(JSON.stringify(big))).facts[4], ['Copies of rows', 'not counted']);
});

test('a share never reads as nothing when something is there', () => {
    assert.equal(share(1, 1000000), 'under 0.1%');
    assert.equal(share(0, 10), '0%');
    assert.equal(share(1, 3), '33%');
    assert.equal(share(1, 20), '5.0%');
});

test('what a column holds is said in a phrase', () => {
    const column = (/** @type {object} */ over) => /** @type {any} */ ({ kind: 'integer', min: null, max: null, mean: null, stdDev: null, minLength: null, maxLength: null, top: [], ...over });
    assert.equal(values(column({ kind: 'empty' })), 'nothing');
    assert.equal(values(column({ min: 7, max: 7, mean: 7, stdDev: 0 })), 'always 7');
    assert.equal(values(column({ kind: 'boolean', top: [{ value: 'true', count: 9 }, { value: 'false', count: 1 }] })), 'true (9), false (1)');
    assert.equal(values(column({ kind: 'mixed', min: 1, max: 9, mean: 5, stdDev: 2, minLength: 2, maxLength: 7 })), '1 to 9, mean 5, spread 2, and text of 2 to 7 characters');
});

test('the end of the log comes with the detail of a run', () => {
    const run = { id: 'exp-1', name: 'train', state: 'failed', metrics: {}, hyperparams: {} };
    const detail = cli.parseShow(JSON.stringify({ schema: 1, run, log_path: '/x/output.log', log_tail: ['Traceback', 3, 'ValueError: bad'], series: [] }));
    assert.deepEqual(detail.logTail, ['Traceback', 'ValueError: bad']);
    // A zernel from before the log tail existed simply has none.
    assert.deepEqual(cli.parseShow(JSON.stringify({ schema: 1, run, series: [] })).logTail, []);
});
