// Copyright (C) 2026 Dyber, Inc.
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const cli = require('../src/cli');
const { PROBLEMS_SHOWN, modelPage, signatureWords } = require('../src/modelPage');

const KEY_ID = 'a10fb2729444e8f890bf33206d8467dcf30e7b5e72afdf3b82a86d4c2906485c';
const SCRIPT_HASH = '702739f28fad9af80f4e4e86f910dac7bdc8de43c19bad905a06e2c417e0cff0';

/** The origin of a model, as zernel writes it. */
const ORIGIN = {
    tool: 'zernel 0.1.0',
    model: 'starter:v1',
    saved_at: '2026-11-12T04:08:54Z',
    run: {
        id: 'exp-20261112-040853-927ea166',
        name: 'train',
        link: 'found',
        state: 'Done',
        started_at: '2026-11-12T04:08:53Z',
        finished_at: '2026-11-12T04:08:54Z',
        duration_secs: 12.6,
        script: 'train.py',
        script_sha256: SCRIPT_HASH,
        git_commit: 'abc1234',
        git_dirty: true,
        settings: { epochs: 30, lr: 0.02 },
        metrics: { accuracy: 0.912, epoch: 30, loss: 0.1707 },
    },
};

/** What `zernel model list --json` prints for one signed and one unsigned model. */
const LISTED = JSON.stringify({
    schema: 1,
    models: [
        {
            name: 'starter',
            tag: 'v1',
            version: '1.0.0',
            size_bytes: 4200,
            saved_at: '2026-11-12T04:08:54.170+00:00',
            git_commit: 'abc1234',
            source_path: 'models/starter.pt',
            path: '/home/ada/.zernel/models/starter/v1',
            signature: { algorithm: 'ML-DSA-65', key_id: KEY_ID, key_name: 'default', own_key: true },
            origin: ORIGIN,
        },
        {
            name: 'other',
            tag: 'latest',
            version: '1.0.0',
            size_bytes: 3,
            saved_at: '2026-11-12T04:09:00+00:00',
            git_commit: null,
            source_path: 'other.json',
            path: '/home/ada/.zernel/models/other/latest',
            signature: null,
            origin: { tool: 'zernel 0.1.0', model: 'other:latest', saved_at: '2026-11-12T04:09:00Z' },
        },
    ],
    signing: { available: true, keys: ['default'] },
});

/**
 * What `zernel model verify --json` prints.
 * @param {Record<string, unknown>} [over]
 */
function verified(over = {}) {
    return JSON.stringify({
        schema: 1,
        model: 'starter:v1',
        path: '/home/ada/.zernel/models/starter/v1',
        state: 'valid',
        message: "These are the files that key 'default' signed.",
        problems: [],
        signature: { algorithm: 'ML-DSA-65', key_id: KEY_ID, key_name: 'default', own_key: true, signed_at: '2026-11-12T04:08:54Z', files: 1 },
        origin: ORIGIN,
        origin_signed: true,
        run_known_here: true,
        ...over,
    });
}

const NOW = { signing: { available: true, keys: ['default'] }, busy: null, home: '/home/ada' };

test('the list says who signed a model and which run wrote it', () => {
    const [starter, other] = cli.parseModels(LISTED);
    assert.deepEqual(starter.signature, { algorithm: 'ML-DSA-65', keyId: KEY_ID, keyName: 'default', ownKey: true });
    assert.equal(starter.runId, 'exp-20261112-040853-927ea166');
    assert.equal(other.signature, null);
    assert.equal(other.runId, null);
    assert.deepEqual(cli.parseSigning(LISTED), { available: true, keys: ['default'] });
});

test('a zernel that says nothing of signing is not taken to be unable to sign', () => {
    assert.deepEqual(cli.parseSigning(JSON.stringify({ schema: 1, models: [] })), { available: null, keys: [] });
});

test('a run id that is not one is not taken from an origin', () => {
    const forged = JSON.parse(LISTED);
    forged.models[0].origin.run.id = 'exp-1; rm -rf ~';
    assert.equal(cli.parseModels(JSON.stringify(forged))[0].runId, null);
});

test('only plain names become a model on a command line', () => {
    assert.equal(cli.modelLabel({ name: 'starter', tag: 'v1' }), 'starter:v1');
    assert.equal(cli.modelLabel({ name: 'llama-3.1', tag: 'fine_tuned.2' }), 'llama-3.1:fine_tuned.2');
    for (const [name, tag] of [
        ['', 'v1'],
        ['starter', ''],
        ['--pub', 'v1'],
        ['starter', '--json'],
        ['../etc', 'v1'],
        ['a..b', 'v1'],
        ['starter', 'v1:x'],
        ['star ter', 'v1'],
    ]) {
        assert.equal(cli.modelLabel({ name, tag }), null, `${name}:${tag}`);
    }
});

test('the finding of a check is read with its signature and origin', () => {
    const check = cli.parseCheck(verified());
    assert.equal(check.state, 'valid');
    assert.equal(check.originSigned, true);
    assert.equal(check.runKnownHere, true);
    assert.deepEqual(check.signature, { algorithm: 'ML-DSA-65', keyId: KEY_ID, keyName: 'default', ownKey: true, signedAt: '2026-11-12T04:08:54Z', files: 1 });
    assert.equal(check.origin?.run?.scriptSha256, SCRIPT_HASH);
    assert.equal(check.origin?.run?.link, 'found');
    assert.equal(check.origin?.run?.gitDirty, true);
    assert.deepEqual(check.origin?.run?.metrics, { accuracy: 0.912, epoch: 30, loss: 0.1707 });
});

test('a finding this version does not know is refused, not guessed at', () => {
    assert.throws(() => cli.parseCheck(verified({ state: 'probably fine' })), (error) => error instanceof cli.CliError && error.kind === 'format');
    assert.throws(() => cli.parseCheck(verified({ schema: 2 })), (error) => error instanceof cli.CliError && error.kind === 'format');
    assert.throws(() => cli.parseCheck('VALID: starter:v1'), (error) => error instanceof cli.CliError && error.kind === 'format');
});

test('a valid signature is shown with who signed and where the model came from', () => {
    const [starter] = cli.parseModels(LISTED);
    const page = modelPage(starter, cli.parseCheck(verified()), NOW);
    assert.equal(page.title, 'starter:v1');
    assert.equal(page.verdict.kind, 'good');
    assert.equal(page.verdict.headline, 'Signed, and unchanged');
    assert.deepEqual(
        page.signature?.rows.map((row) => row.label),
        ['Signed by', 'Algorithm', 'Key id', 'Signed', 'Files covered'],
    );
    assert.equal(page.signature?.rows[0].value, 'your key "default"');
    assert.equal(page.signature?.rows[1].value, 'ML-DSA-65');
    assert.equal(page.signature?.rows[2].value, KEY_ID.slice(0, 16));
    assert.match(page.signature?.rows[3].value ?? '', /as the signer states$/);

    assert.equal(page.origin?.title, 'Where it came from, as the signer states it');
    const rows = Object.fromEntries((page.origin?.rows ?? []).map((row) => [row.label, row.value]));
    assert.equal(rows.Run, 'exp-20261112-040853-927ea166');
    assert.equal(rows['Tied to the model'], 'the model was last written in the folder of this run while it ran');
    assert.equal(rows.Script, 'train.py');
    assert.equal(rows['SHA-256 of the script'], SCRIPT_HASH);
    assert.equal(rows['Git commit'], 'abc1234, with changes that were not committed');
    assert.deepEqual(page.origin?.settings, [
        { label: 'epochs', value: '30' },
        { label: 'lr', value: '0.02' },
    ]);
    assert.deepEqual(
        page.origin?.results.map((row) => row.label),
        ['accuracy', 'epoch', 'loss'],
    );
    assert.match(page.origin?.note ?? '', /in the records of this machine/);

    assert.deepEqual(
        page.actions.map((action) => action.id),
        ['verify', 'openRun', 'openFolder'],
    );
    assert.equal(
        page.facts.find((fact) => fact.label === 'Folder')?.value,
        '~/.zernel/models/starter/v1',
    );
});

test('the page never says more than a signature shows', () => {
    const [starter] = cli.parseModels(LISTED);
    const page = modelPage(starter, cli.parseCheck(verified()), NOW);
    const all = JSON.stringify(page);
    // Words for things that were not established.
    assert.ok(!/FIPS|validated|certified|tamper|trusted|secure\b|quantum.?safe/i.test(all), all);
    // "safe to load" is there once: where the page says a signature does not show it.
    assert.equal((all.match(/safe to load/g) ?? []).length, 1);
    assert.match(page.meaning.join(' '), /does not show that the account is true, or that the model is good or safe to load/);
    assert.match(page.meaning.join(' '), /without a passphrase/);
    // No long dashes or arrows anywhere on the page.
    assert.ok(!/[‒-―←-⇿]/.test(all));
});

test('changed files are named, and signing again is not offered', () => {
    const [starter] = cli.parseModels(LISTED);
    const problems = Array.from({ length: PROBLEMS_SHOWN + 3 }, (_, i) => `changed: part-${i}.bin`);
    const check = cli.parseCheck(
        verified({ state: 'changed', message: "The signature of key 'default' is valid, but these are NOT the files that were signed.", problems }),
    );
    const page = modelPage(starter, check, NOW);
    assert.equal(page.verdict.kind, 'bad');
    assert.equal(page.verdict.headline, 'Changed since it was signed');
    assert.equal(page.verdict.problems.length, PROBLEMS_SHOWN);
    assert.equal(page.verdict.more, 3);
    assert.match(page.verdict.detail, /Save the model again/);
    assert.ok(!page.actions.some((action) => action.id === 'sign'));
    // What was signed is still shown: it is what the signature covers.
    assert.equal(page.origin?.title, 'Where it came from, as the signer states it');
});

test('an unsigned model offers to sign, with a key or by making one', () => {
    const [, other] = cli.parseModels(LISTED);
    const check = cli.parseCheck(
        verified({
            model: 'other:latest',
            state: 'unsigned',
            message: 'Not signed.',
            signature: null,
            origin: { tool: 'zernel 0.1.0', model: 'other:latest', saved_at: '2026-11-12T04:09:00Z' },
            origin_signed: false,
            run_known_here: null,
        }),
    );
    const withKey = modelPage(other, check, NOW);
    assert.equal(withKey.verdict.kind, 'plain');
    assert.equal(withKey.verdict.headline, 'Not signed');
    assert.deepEqual(withKey.actions[0], { id: 'sign', label: 'Sign', primary: true });
    assert.equal(withKey.signature, null);
    assert.equal(withKey.origin?.title, 'Where it came from, as noted when it was saved');
    assert.match(withKey.origin?.note ?? '', /not signed/i);
    assert.match(withKey.origin?.note ?? '', /No run is on record/);

    const withoutKey = modelPage(other, check, { ...NOW, signing: { available: true, keys: [] } });
    assert.deepEqual(withoutKey.actions[0], { id: 'sign', label: 'Make a Key and Sign', primary: true });
    assert.match(withoutKey.verdict.detail, /needs a key of your own/);

    const cannot = modelPage(other, check, { ...NOW, signing: { available: false, keys: [] } });
    assert.ok(!cannot.actions.some((action) => action.id === 'sign'));
    assert.match(cannot.verdict.detail, /OpenSSL 3\.5 or later/);
});

test('a signature by a key that is not here is not passed off as checked', () => {
    const [starter] = cli.parseModels(LISTED);
    const check = cli.parseCheck(
        verified({
            state: 'unknown_signer',
            message: 'Signed by a key that is not in your key store (id a10fb2729444e8f8). Nothing can be said about it without the signer\'s public key.',
            signature: { algorithm: 'ML-DSA-65', key_id: KEY_ID, key_name: null, own_key: false, signed_at: null, files: null },
            origin_signed: false,
        }),
    );
    const page = modelPage(starter, check, NOW);
    assert.equal(page.verdict.kind, 'warn');
    assert.equal(page.signature?.rows[0].value, 'a key that is not in your key store');
    assert.ok(!page.signature?.rows.some((row) => row.label === 'Signed'));
    assert.equal(page.origin?.title, 'Where it came from, as noted when it was saved');
    assert.ok(!page.meaning.some((line) => /Your key is a file/.test(line)));
});

test('while zernel is reading the model the page says so and offers nothing to press but the folder', () => {
    const [starter] = cli.parseModels(LISTED);
    const checking = modelPage(starter, null, { ...NOW, busy: 'checking' });
    assert.equal(checking.verdict.kind, 'busy');
    assert.equal(checking.verdict.headline, 'Checking the signature');
    assert.deepEqual(
        checking.actions.map((action) => action.id),
        ['openFolder'],
    );
    assert.equal(checking.signature, null);
    const signing = modelPage(starter, cli.parseCheck(verified({ state: 'unsigned', signature: null })), { ...NOW, busy: 'signing' });
    assert.equal(signing.verdict.headline, 'Signing');
    assert.equal(signing.origin, null);
});

test('a row of the list says "verified" only after a check', () => {
    const [starter, other] = cli.parseModels(LISTED);
    assert.deepEqual(signatureWords(starter, null), { words: 'signed by "default", not checked yet', icon: 'shield', tone: 'plain' });
    assert.equal(signatureWords(starter, 'valid').words, 'signature verified');
    assert.equal(signatureWords(starter, 'valid').tone, 'good');
    assert.equal(signatureWords(starter, 'changed').tone, 'bad');
    assert.equal(signatureWords(starter, 'unknown_signer').tone, 'warn');
    assert.equal(signatureWords(other, null).words, 'not signed');
    const stranger = { ...starter, signature: { algorithm: 'ML-DSA-65', keyId: KEY_ID, keyName: null, ownKey: false } };
    assert.equal(signatureWords(stranger, null).words, 'signed by a key you do not have, not checked yet');
});
