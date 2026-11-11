// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * The look of the editor lives beside this extension, in ../look and
 * ../skel. Nothing there has code to test, but its parts must agree with
 * each other, and that is checked here.
 */

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = path.join(__dirname, '..', '..');
const look = JSON.parse(fs.readFileSync(path.join(root, 'look', 'package.json'), 'utf8'));
const theme = require(path.join(root, 'look', 'build-theme.js'));

/** Settings files of the editor may hold comments. */
function settings(/** @type {string} */ file) {
    return JSON.parse(fs.readFileSync(file, 'utf8').replace(/^\s*\/\/.*$/gm, ''));
}

test('the settings a new user starts with repeat the defaults of the look, and do not contradict them', () => {
    const defaults = look.contributes.configurationDefaults;
    const first = settings(path.join(root, 'skel', 'settings.json'));
    assert.ok(Object.keys(first).length > 0);
    for (const [name, value] of Object.entries(first)) {
        assert.ok(name in defaults, `${name} is in skel/settings.json and not a default of the look`);
        assert.deepEqual(value, defaults[name], name);
    }
});

test('the theme the defaults choose is the theme the look brings', () => {
    const [entry] = look.contributes.themes;
    assert.equal(look.contributes.configurationDefaults['workbench.colorTheme'], entry.label);
    const file = path.join(root, 'look', entry.path);
    const onDisk = JSON.parse(fs.readFileSync(file, 'utf8'));
    assert.equal(onDisk.name, entry.label);
    assert.equal(onDisk.type, entry.uiTheme === 'vs' ? 'light' : 'dark');
});

test('the theme file is what build-theme.js writes: nobody edited it by hand, or forgot to run it', () => {
    const onDisk = JSON.parse(fs.readFileSync(path.join(root, 'look', 'themes', 'zernel-lattice-light.json'), 'utf8'));
    assert.deepEqual(onDisk.colors, theme.colors);
    assert.deepEqual(onDisk.tokenColors, theme.tokenColors);
});

test('every piece of text in the theme can be read', () => {
    for (const [name, foreground, background] of theme.TEXT) {
        const ratio = theme.contrast(foreground, background);
        assert.ok(ratio >= 4.5, `${name}: ${foreground} on ${background} is ${ratio.toFixed(2)} to 1`);
    }
});

test('the look names nothing of another product', () => {
    const text = JSON.stringify(look) + fs.readFileSync(path.join(root, 'look', 'themes', 'zernel-lattice-light.json'), 'utf8');
    for (const word of ['Aero', 'Vista', 'Windows', 'Segoe', 'Visual Studio']) {
        assert.equal(text.includes(word), false, word);
    }
});
