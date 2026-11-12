// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * What the page of a saved model says, worked out from what zernel found.
 *
 * The page itself (media/model.js) only lays this out. All wording and all
 * choices about what to show are made here, where they can be tested
 * without an editor. Nothing here checks or signs anything: zernel does,
 * with ML-DSA through the OpenSSL of the system.
 *
 * The wording keeps to what a signature shows. It shows that these are
 * the files, and this is the account of their origin, that the holder of
 * a key signed. It does not show that the account is true or that the
 * model is good, and the page never says so.
 */

const format = require('./format');

/**
 * @typedef {import('./cli').Model} Model
 * @typedef {import('./cli').ModelCheck} ModelCheck
 * @typedef {import('./cli').Signing} Signing
 *
 * @typedef {Object} Fact
 * @property {string} label
 * @property {string} value
 * @property {boolean} [mono] a value to be read letter by letter, such as a hash
 *
 * @typedef {Object} Action
 * @property {'verify' | 'sign' | 'openRun' | 'openFolder'} id
 * @property {string} label
 * @property {boolean} [primary]
 *
 * @typedef {Object} Verdict
 * @property {'good' | 'bad' | 'warn' | 'plain' | 'busy'} kind
 * @property {string} headline
 * @property {string} detail
 * @property {string[]} problems what differs from what was signed
 * @property {number} more problems that are not listed
 *
 * @typedef {Object} OriginSection
 * @property {string} title
 * @property {string} note
 * @property {Fact[]} rows
 * @property {Fact[]} settings
 * @property {Fact[]} results
 *
 * @typedef {Object} ModelPage
 * @property {string} title
 * @property {Verdict} verdict
 * @property {Fact[]} facts
 * @property {{title: string, rows: Fact[]} | null} signature
 * @property {OriginSection | null} origin
 * @property {string[]} meaning what a signature shows, and what it does not
 * @property {Action[]} actions
 */

/** How many of the differences from what was signed are listed. */
const PROBLEMS_SHOWN = 12;

/**
 * A path with the home folder written as ~.
 * @param {string} file
 * @param {string} home
 */
function tilde(file, home) {
    return home && (file === home || file.startsWith(`${home}/`)) ? `~${file.slice(home.length)}` : file;
}

/** @param {string} id */
function shortId(id) {
    return id.length > 16 ? id.slice(0, 16) : id;
}

/**
 * Who signed, in words.
 * @param {{keyName: string | null, ownKey: boolean}} signature
 */
function signer(signature) {
    if (signature.keyName === null) {
        return 'a key that is not in your key store';
    }
    return signature.ownKey ? `your key "${signature.keyName}"` : `the key "${signature.keyName}" in your key store`;
}

/**
 * @param {ModelCheck | null} check
 * @param {'checking' | 'signing' | null} busy
 * @param {Signing} signing
 * @returns {Verdict}
 */
function verdict(check, busy, signing) {
    /** @type {(kind: Verdict['kind'], headline: string, detail: string, problems?: string[]) => Verdict} */
    const say = (kind, headline, detail, problems = []) => ({
        kind,
        headline,
        detail,
        problems: problems.slice(0, PROBLEMS_SHOWN),
        more: Math.max(0, problems.length - PROBLEMS_SHOWN),
    });
    if (busy === 'signing') {
        return say('busy', 'Signing', 'zernel is reading every file of the model and signing what it finds.');
    }
    if (busy === 'checking' || check === null) {
        return say('busy', 'Checking the signature', 'zernel is reading every file of the model. For a large one this takes a while.');
    }
    switch (check.state) {
        case 'valid':
            return say('good', 'Signed, and unchanged', check.message);
        case 'changed':
            return say('bad', 'Changed since it was signed', `${check.message} Save the model again from files you trust.`, check.problems);
        case 'invalid':
            return say('bad', 'The signature cannot be relied on', check.message);
        case 'unknown_signer':
            return say('warn', 'Signed by a key you do not have', `${check.message} Add it with: zernel pqc import <file> --name <name>`);
        case 'unavailable':
            return say('warn', 'Cannot be checked on this machine', check.message);
        default: {
            const how =
                signing.available === false
                    ? 'This machine cannot sign: its OpenSSL has no ML-DSA. OpenSSL 3.5 or later is needed.'
                    : signing.keys.length === 0
                      ? 'Signing it needs a key of your own, which you do not have yet.'
                      : 'Sign it to be able to tell later whether a file of it has changed.';
            return say('plain', 'Not signed', `Nothing vouches for these files. ${how}`);
        }
    }
}

/**
 * @param {Record<string, unknown>} values
 * @param {(value: unknown) => string} show
 * @returns {Fact[]}
 */
function pairs(values, show) {
    return Object.keys(values)
        .sort()
        .map((key) => ({ label: key, value: show(values[key]) }));
}

/** @param {unknown} value */
function setting(value) {
    if (typeof value === 'string') {
        return value;
    }
    return value === null || value === undefined ? '' : JSON.stringify(value);
}

/**
 * @param {ModelCheck} check
 * @returns {OriginSection | null}
 */
function originSection(check) {
    const origin = check.origin;
    const title = check.originSigned ? 'Where it came from, as the signer states it' : 'Where it came from, as noted when it was saved';
    if (origin === null) {
        if (!check.originSigned) {
            return null;
        }
        return { title, note: 'The signature covers the files only. It states no origin.', rows: [], settings: [], results: [] };
    }
    /** @type {Fact[]} */
    const rows = [];
    const saved = format.dateTime(origin.savedAt);
    if (saved) {
        rows.push({ label: 'Saved', value: origin.tool ? `${saved}, by ${origin.tool}` : saved });
    }
    const run = origin.run;
    if (run === null) {
        return {
            title,
            note: `${check.originSigned ? '' : 'This note is not signed. '}No run is on record for this model, so nothing says how it was made.`,
            rows,
            settings: [],
            results: [],
        };
    }
    rows.push({ label: 'Run', value: run.id, mono: true });
    const went = [run.state, format.dateTime(run.startedAt), format.duration(run.durationSecs)].filter((part) => part !== '');
    if (went.length > 0) {
        rows.push({ label: 'It went', value: went.join(', ') });
    }
    rows.push({
        label: 'Tied to the model',
        value: run.link === 'named' ? 'named by whoever saved the model' : 'the model was last written in the folder of this run while it ran',
    });
    if (run.script) {
        rows.push({ label: 'Script', value: run.script, mono: true });
    }
    if (run.scriptSha256) {
        rows.push({ label: 'SHA-256 of the script', value: run.scriptSha256, mono: true });
    }
    if (run.gitCommit) {
        const dirty = run.gitDirty === true ? ', with changes that were not committed' : run.gitDirty === false ? ', with nothing uncommitted' : '';
        rows.push({ label: 'Git commit', value: `${run.gitCommit}${dirty}`, mono: run.gitDirty === null });
    }
    const notes = [];
    if (!check.originSigned) {
        notes.push('This note is not signed: it is what zernel wrote down on this machine.');
    }
    if (check.runKnownHere === true) {
        notes.push('The run is in the records of this machine.');
    } else if (check.runKnownHere === false) {
        notes.push('The run is not in the records of this machine.');
    }
    return {
        title,
        note: notes.join(' '),
        rows,
        settings: pairs(run.settings, setting),
        results: pairs(run.metrics, format.number),
    };
}

/**
 * @param {ModelCheck | null} check
 * @returns {string[]}
 */
function meaning(check) {
    const lines = [
        'A valid signature shows that these are the files, and this is the account of their origin, that the holder of the key signed. The signature is ML-DSA, made and checked by the OpenSSL of this machine.',
        'It does not show that the account is true, or that the model is good or safe to load. The origin is what the zernel of the signer wrote down.',
    ];
    if (check?.signature?.ownKey) {
        lines.push(
            `Your key is a file of yours in ~/.zernel/pqc, without a passphrase. Whoever is to check your models needs its public half, ~/.zernel/pqc/${check.signature.keyName}.pub.pem.`,
        );
    }
    return lines;
}

/**
 * @param {Model} model
 * @param {ModelCheck | null} check what zernel found, or null before the first check
 * @param {Object} now
 * @param {Signing} now.signing
 * @param {'checking' | 'signing' | null} now.busy
 * @param {string} now.home the home folder, to write paths short
 * @returns {ModelPage}
 */
function modelPage(model, check, now) {
    /** @type {Fact[]} */
    const facts = [];
    const saved = format.dateTime(model.savedAt);
    if (saved) {
        facts.push({ label: 'Saved', value: saved });
    }
    facts.push({ label: 'Size', value: format.memory(model.sizeBytes) });
    if (model.version) {
        facts.push({ label: 'Version', value: model.version });
    }
    facts.push({ label: 'Folder', value: tilde(model.path, now.home), mono: true });

    /** @type {ModelPage['signature']} */
    let signature = null;
    if (check?.signature) {
        const s = check.signature;
        /** @type {Fact[]} */
        const rows = [
            { label: 'Signed by', value: signer(s) },
            { label: 'Algorithm', value: s.algorithm },
            { label: 'Key id', value: shortId(s.keyId), mono: true },
        ];
        const signedAt = s.signedAt ? format.dateTime(s.signedAt) : '';
        if (signedAt) {
            rows.push({ label: 'Signed', value: `${signedAt}, as the signer states` });
        }
        if (s.files !== null) {
            rows.push({ label: 'Files covered', value: String(s.files) });
        }
        signature = { title: 'Signature', rows };
    }

    /** @type {Action[]} */
    const actions = [];
    if (now.busy === null && check !== null) {
        if (check.state === 'unsigned' && now.signing.available !== false) {
            actions.push({ id: 'sign', label: now.signing.keys.length === 0 ? 'Make a Key and Sign' : 'Sign', primary: true });
        }
        actions.push({ id: 'verify', label: 'Check Again' });
        if (check.origin?.run && check.runKnownHere === true) {
            actions.push({ id: 'openRun', label: 'Open the Run' });
        }
    }
    actions.push({ id: 'openFolder', label: 'Open Folder' });

    return {
        title: `${model.name}:${model.tag}`,
        verdict: verdict(check, now.busy, now.signing),
        facts,
        signature,
        origin: check && now.busy !== 'signing' ? originSection(check) : null,
        meaning: meaning(check),
        actions,
    };
}

/**
 * The signature of a model in a few words, for the list. Only a check
 * that was made says "verified" or "changed": a list checks nothing.
 * @param {Model} model
 * @param {ModelCheck['state'] | null} checked what the last check of this model found, if one was made
 * @returns {{words: string, icon: string, tone: 'good' | 'bad' | 'warn' | 'plain'}}
 */
function signatureWords(model, checked) {
    switch (checked) {
        case 'valid':
            return { words: 'signature verified', icon: 'verified-filled', tone: 'good' };
        case 'changed':
            return { words: 'changed since it was signed', icon: 'warning', tone: 'bad' };
        case 'invalid':
            return { words: 'signature not valid', icon: 'warning', tone: 'bad' };
        case 'unknown_signer':
            return { words: 'signed by a key you do not have', icon: 'question', tone: 'warn' };
        case 'unavailable':
            return { words: 'signed, cannot be checked here', icon: 'question', tone: 'warn' };
        case 'unsigned':
            return { words: 'not signed', icon: 'package', tone: 'plain' };
        default:
            break;
    }
    if (model.signature === null) {
        return { words: 'not signed', icon: 'package', tone: 'plain' };
    }
    const who = model.signature.keyName === null ? 'a key you do not have' : `"${model.signature.keyName}"`;
    return { words: `signed by ${who}, not checked yet`, icon: 'shield', tone: 'plain' };
}

module.exports = { PROBLEMS_SHOWN, modelPage, signatureWords, signer, tilde };
