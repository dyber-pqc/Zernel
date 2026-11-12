// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * What the ML tools page says, worked out from what zernel reported.
 *
 * The page itself (media/tools.js) only lays this out. All wording and all
 * choices about what to show are made here, where they can be tested
 * without an editor. Nothing here installs anything: a button on the page
 * asks the extension, which runs `zernel install`.
 */

const cli = require('./cli');

/**
 * @typedef {import('./cli').Tool} Tool
 * @typedef {import('./cli').Tools} Tools
 *
 * @typedef {Object} Row
 * @property {string} name
 * @property {string} summary
 * @property {string} state in words
 * @property {'installed' | 'missing' | 'blocked' | 'busy'} kind
 * @property {'install' | 'remove' | null} action what the button of the row does
 * @property {string} actionLabel
 *
 * @typedef {Object} Group
 * @property {string} title
 * @property {Row[]} rows
 *
 * @typedef {Object} Models
 * @property {string} intro
 * @property {string[]} names
 * @property {boolean} canFetch
 *
 * @typedef {Object} ToolsPage
 * @property {string} where where tools go
 * @property {string} builds which builds are taken, and why
 * @property {Group[]} groups
 * @property {Models | null} models the models of the Ollama on this machine, when there is one
 * @property {boolean} working true while a tool is being installed or removed
 */

/** Which tools stand together on the page. A tool that is not named here goes under "Other". */
const GROUPS = Object.freeze([
    { title: 'Frameworks', names: ['pytorch', 'jax', 'tensorflow'] },
    { title: 'Language models', names: ['transformers', 'peft', 'llamacpp', 'vllm'] },
    { title: 'Data and plots', names: ['sklearn', 'pandas', 'matplotlib'] },
    { title: 'Notebooks, tracking and demos', names: ['jupyter', 'tensorboard', 'mlflow', 'wandb', 'gradio'] },
    { title: 'Retrieval', names: ['langchain', 'chromadb', 'faiss'] },
    { title: 'Model server', names: ['ollama'] },
]);

/**
 * A path with the home folder written as ~.
 * @param {string} file
 * @param {string} home
 */
function tilde(file, home) {
    return home && (file === home || file.startsWith(`${home}/`)) ? `~${file.slice(home.length)}` : file;
}

/**
 * Where tools go, in a sentence.
 * @param {Tools['environment']} environment
 * @param {string} home
 */
function whereLine(environment, home) {
    const version = environment.pythonVersion ? ` (Python ${environment.pythonVersion})` : '';
    if (environment.source === 'named' || environment.source === 'activated') {
        return `Tools go into ${tilde(environment.python, home)}${version}, the Python this editor was started with.`;
    }
    if (environment.exists) {
        return `Installed for you alone, in ${tilde(environment.path, home)}${version}.`;
    }
    return `Nothing is installed yet. The first install makes your ML environment, ${tilde(environment.path, home)}.`;
}

/**
 * Which builds are taken, in a sentence.
 * @param {Tools['nvidiaGpu']} gpu
 */
function buildsLine(gpu) {
    if (gpu === 'working') {
        return 'An NVIDIA GPU was found: builds that use it are taken.';
    }
    if (gpu === 'no_driver') {
        return 'An NVIDIA GPU is there, but no driver reports it: builds for the processor are taken.';
    }
    return 'No NVIDIA GPU was found: builds for the processor are taken.';
}

/**
 * @param {Tool} tool
 * @param {Tools['nvidiaGpu']} gpu
 * @param {string | null} busy the tool being worked on
 * @returns {Row}
 */
function row(tool, gpu, busy) {
    if (busy === tool.name) {
        return { name: tool.name, summary: tool.summary, state: 'working, see the terminal', kind: 'busy', action: null, actionLabel: '' };
    }
    const blocked = !tool.installed && tool.needsNvidiaGpu && gpu !== 'working';
    return {
        name: tool.name,
        summary: tool.summary,
        state: cli.toolState(tool, gpu),
        kind: tool.installed ? 'installed' : blocked ? 'blocked' : 'missing',
        // While one tool is being worked on, the others wait their turn.
        action: busy !== null ? null : tool.installed ? 'remove' : 'install',
        actionLabel: tool.installed ? 'Remove' : 'Install',
    };
}

/**
 * @param {Tools} found what `zernel install --list --json` said
 * @param {Object} now
 * @param {string | null} now.busy the tool being installed or removed
 * @param {{models: string[]} | null} now.ollama the Ollama answering on this machine
 * @param {string} now.home the home folder, to write paths short
 * @returns {ToolsPage}
 */
function toolsPage(found, now) {
    const placed = new Set();
    /** @type {Group[]} */
    const groups = [];
    for (const group of GROUPS) {
        const rows = group.names
            .map((name) => found.tools.find((tool) => tool.name === name))
            .filter((tool) => tool !== undefined)
            .map((tool) => {
                placed.add(tool.name);
                return row(tool, found.nvidiaGpu, now.busy);
            });
        if (rows.length > 0) {
            groups.push({ title: group.title, rows });
        }
    }
    const others = found.tools.filter((tool) => !placed.has(tool.name));
    if (others.length > 0) {
        groups.push({ title: 'Other', rows: others.map((tool) => row(tool, found.nvidiaGpu, now.busy)) });
    }

    /** @type {Models | null} */
    let models = null;
    if (now.ollama) {
        const names = [...now.ollama.models].sort();
        models = {
            intro:
                names.length === 0
                    ? 'Ollama is running on this machine and has no models yet. Fetch one by name: the names are listed at ollama.com/library.'
                    : 'The models of the Ollama on this machine. Each answers on this machine only.',
            names,
            canFetch: true,
        };
    }

    return {
        where: whereLine(found.environment, now.home),
        builds: buildsLine(found.nvidiaGpu),
        groups,
        models,
        working: now.busy !== null,
    };
}

module.exports = { GROUPS, buildsLine, tilde, toolsPage, whereLine };
