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

test('the themes the defaults choose are themes the look brings, light for light and dark for dark', () => {
    const defaults = look.contributes.configurationDefaults;
    /** @type {Map<string, {label: string, uiTheme: string, path: string}>} */
    const brought = new Map(look.contributes.themes.map((/** @type {any} */ entry) => [entry.label, entry]));
    assert.equal(look.contributes.themes[0].label, defaults['workbench.colorTheme']);
    assert.equal(brought.get(defaults['workbench.preferredLightColorTheme'])?.uiTheme, 'vs');
    assert.equal(brought.get(defaults['workbench.preferredDarkColorTheme'])?.uiTheme, 'vs-dark');
    for (const entry of brought.values()) {
        const onDisk = JSON.parse(fs.readFileSync(path.join(root, 'look', entry.path), 'utf8'));
        assert.equal(onDisk.name, entry.label);
        assert.equal(onDisk.type, entry.uiTheme === 'vs' ? 'light' : 'dark');
    }
});

test('each theme file is what build-theme.js writes: nobody edited one by hand, or forgot to run it', () => {
    assert.deepEqual(
        theme.THEMES.map((/** @type {any} */ t) => t.name).sort(),
        look.contributes.themes.map((/** @type {any} */ entry) => entry.label).sort(),
    );
    for (const built of theme.THEMES) {
        const onDisk = JSON.parse(fs.readFileSync(path.join(root, 'look', 'themes', built.file), 'utf8'));
        assert.deepEqual(onDisk.colors, built.colors, built.name);
        assert.deepEqual(onDisk.tokenColors, built.tokenColors, built.name);
    }
});

test('every piece of text in every theme can be read', () => {
    for (const built of theme.THEMES) {
        for (const [name, foreground, background] of built.TEXT) {
            const ratio = theme.contrast(foreground, background);
            assert.ok(ratio >= 4.5, `${built.name}, ${name}: ${foreground} on ${background} is ${ratio.toFixed(2)} to 1`);
        }
    }
});

test('the look names nothing of another product', () => {
    let text = JSON.stringify(look);
    for (const built of theme.THEMES) {
        text += fs.readFileSync(path.join(root, 'look', 'themes', built.file), 'utf8');
    }
    for (const word of ['Aero', 'Vista', 'Windows', 'Segoe', 'Visual Studio']) {
        assert.equal(text.includes(word), false, word);
    }
});
