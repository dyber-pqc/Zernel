// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * The ML tools page, inside the web view of the editor.
 *
 * It lays out what the extension sends (src/toolsPage.js decides what that
 * is) and tells the extension which button was pressed. It installs
 * nothing itself. Every value is put on the page as text.
 */
(function () {
    'use strict';

    /** @typedef {import('../src/toolsPage').ToolsPage} ToolsPage */

    // @ts-ignore: provided by the editor inside a web view
    const vscode = acquireVsCodeApi();
    const root = /** @type {HTMLElement} */ (document.getElementById('tools'));

    /**
     * @param {string} tag
     * @param {{class?: string, text?: string, title?: string}} [options]
     * @param {(Node | null)[]} [children]
     */
    function el(tag, options = {}, children = []) {
        const node = document.createElement(tag);
        if (options.class) {
            node.className = options.class;
        }
        if (options.text !== undefined) {
            node.textContent = options.text;
        }
        if (options.title) {
            node.title = options.title;
        }
        for (const child of children) {
            if (child) {
                node.appendChild(child);
            }
        }
        return node;
    }

    /**
     * @param {string} label
     * @param {{type: string, name?: string}} message what pressing it sends
     * @param {{primary?: boolean, about?: string}} [options]
     */
    function button(label, message, options = {}) {
        const node = /** @type {HTMLButtonElement} */ (el('button', { text: label, class: options.primary ? 'primary' : '' }));
        node.type = 'button';
        if (options.about) {
            // Said to a screen reader in place of the bare label.
            node.setAttribute('aria-label', options.about);
        }
        node.addEventListener('click', () => vscode.postMessage(message));
        return node;
    }

    /**
     * The state of a tool: a dot for the eye and the same in words.
     * @param {import('../src/toolsPage').Row} row
     */
    function state(row) {
        return el('span', { class: `state tool-${row.kind}` }, [el('span', { class: 'dot' }), el('span', { text: row.state })]);
    }

    /** @param {import('../src/toolsPage').Group} group */
    function groupTable(group) {
        const body = el('tbody');
        for (const row of group.rows) {
            const action =
                row.action === null
                    ? null
                    : button(
                          row.actionLabel,
                          { type: row.action, name: row.name },
                          { primary: row.action === 'install' && row.kind === 'missing', about: `${row.actionLabel} ${row.name}` },
                      );
            const name = el('th', { text: row.name, class: 'tool-name' });
            name.setAttribute('scope', 'row');
            body.appendChild(el('tr', {}, [name, el('td', { text: row.summary, class: 'tool-what' }), el('td', { class: 'tool-state' }, [state(row)]), el('td', { class: 'tool-action' }, [action])]));
        }
        const table = el('table', { class: 'tools' }, [body]);
        table.setAttribute('aria-label', group.title);
        return el('section', {}, [el('h3', { text: group.title }), table]);
    }

    /** @param {NonNullable<ToolsPage['models']>} models */
    function modelsSection(models) {
        const section = el('section', {}, [el('h3', { text: 'Models of Ollama' }), el('p', { class: 'quiet', text: models.intro })]);
        if (models.names.length > 0) {
            const body = el('tbody');
            for (const name of models.names) {
                const head = el('th', { text: name, class: 'tool-name' });
                head.setAttribute('scope', 'row');
                body.appendChild(
                    el('tr', {}, [
                        head,
                        el('td', { class: 'tool-action' }, [
                            button('Talk to It', { type: 'talk', name }, { about: `Talk to ${name}` }),
                            button('Remove', { type: 'removeModel', name }, { about: `Remove ${name}` }),
                        ]),
                    ]),
                );
            }
            const table = el('table', { class: 'tools models' }, [body]);
            table.setAttribute('aria-label', 'Models of Ollama');
            section.appendChild(table);
        }
        if (models.canFetch) {
            section.appendChild(el('div', { class: 'actions' }, [button('Fetch a Model', { type: 'fetchModel' }, { primary: models.names.length === 0 })]));
        }
        return section;
    }

    /** @param {ToolsPage} page */
    function render(page) {
        const head = el('header', { class: 'tools-head' }, [
            el('div', {}, [el('h1', { text: 'ML tools' }), el('p', { class: 'where', text: page.where }), el('p', { class: 'quiet', text: page.builds })]),
            el('div', { class: 'actions' }, [button('Refresh', { type: 'refresh' })]),
        ]);
        const children = [head];
        if (page.working) {
            children.push(el('p', { class: 'note working', text: 'A tool is being worked on. What it prints is in the terminal below. The others can be chosen when it is done.' }));
        }
        for (const group of page.groups) {
            children.push(groupTable(group));
            // The models stand right under the server that holds them.
            if (group.title === 'Model server' && page.models) {
                children.push(modelsSection(page.models));
            }
        }
        if (page.models && !page.groups.some((group) => group.title === 'Model server')) {
            children.push(modelsSection(page.models));
        }
        children.push(
            el('p', {
                class: 'quiet foot',
                text: 'Python tools go into one environment of your own. Nothing needs administrator rights, and the Python of the system is not changed. The same from a terminal: zernel install --list',
            }),
        );
        root.replaceChildren(...children);
    }

    window.addEventListener('message', (event) => {
        const message = event.data;
        if (message?.type === 'tools') {
            render(message.page);
        } else if (message?.type === 'problem') {
            const parts = [el('h1', { text: 'ML tools' }), el('p', { class: message.waiting ? 'quiet' : 'problem', text: String(message.text) })];
            if (!message.waiting) {
                parts.push(el('div', { class: 'actions' }, [button('Try Again', { type: 'refresh' })]));
            }
            root.replaceChildren(...parts);
        }
    });

    vscode.postMessage({ type: 'ready' });
})();
