// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { BUTTONS } = require('../src/toolbar');

const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'package.json'), 'utf8'));

test('every button of the toolbar runs a command ML Studio has, also in the Command Palette', () => {
    const commands = new Set(manifest.contributes.commands.map((/** @type {any} */ c) => c.command));
    const views = new Set(Object.values(manifest.contributes.views).flat().map((/** @type {any} */ v) => `${v.id}.focus`));
    for (const button of BUTTONS) {
        assert.ok(commands.has(button.command) || views.has(button.command), `${button.id}: ${button.command}`);
    }
    assert.equal(new Set(BUTTONS.map((b) => b.id)).size, BUTTONS.length);
});

test('the toolbar can be switched off, and its words are plain', () => {
    assert.equal(manifest.contributes.configuration.properties['zernel.toolbar.show'].default, true);
    for (const button of BUTTONS) {
        assert.match(button.text, /^\$\([a-z-]+\) \S/);
        assert.doesNotMatch(button.text + button.tooltip, new RegExp(`[${String.fromCharCode(0x2013, 0x2014, 0x2192)}]`));
    }
});
