// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * The page of a saved model, inside the web view of the editor.
 *
 * It lays out what the extension sends (src/modelPage.js decides what that
 * is) and tells the extension which button was pressed. It checks and
 * signs nothing itself. Every value is put on the page as text.
 */
(function () {
    'use strict';

    /**
     * @typedef {import('../src/modelPage').ModelPage} ModelPage
     * @typedef {import('../src/modelPage').Fact} Fact
     */

    // @ts-ignore: provided by the editor inside a web view
    const vscode = acquireVsCodeApi();
    const root = /** @type {HTMLElement} */ (document.getElementById('model'));

    /**
     * @param {string} tag
     * @param {{class?: string, text?: string}} [options]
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
        for (const child of children) {
            if (child) {
                node.appendChild(child);
            }
        }
        return node;
    }

    /**
     * @param {string} label
     * @param {string} type what pressing it sends
     * @param {boolean} [primary]
     */
    function button(label, type, primary) {
        const node = /** @type {HTMLButtonElement} */ (el('button', { text: label, class: primary ? 'primary' : '' }));
        node.type = 'button';
        node.addEventListener('click', () => vscode.postMessage({ type }));
        return node;
    }

    /**
     * Facts as a list of terms: the label, then the value under it.
     * @param {Fact[]} facts
     * @param {string} [extra] a class for the list
     */
    function terms(facts, extra) {
        const list = el('dl', { class: extra ? `terms ${extra}` : 'terms' });
        for (const fact of facts) {
            list.appendChild(el('dt', { text: fact.label }));
            list.appendChild(el('dd', { text: fact.value, class: fact.mono ? 'mono' : '' }));
        }
        return list;
    }

    /**
     * Names and values side by side: the settings of a run, its results.
     * @param {string} title
     * @param {Fact[]} facts
     */
    function pairs(title, facts) {
        if (facts.length === 0) {
            return null;
        }
        const body = el('tbody');
        for (const fact of facts) {
            const head = el('th', { text: fact.label });
            head.setAttribute('scope', 'row');
            body.appendChild(el('tr', {}, [head, el('td', { text: fact.value, class: 'value' })]));
        }
        const table = el('table', { class: 'pairs' }, [body]);
        table.setAttribute('aria-label', title);
        return el('div', { class: 'pairs-box' }, [el('h4', { text: title }), table]);
    }

    /** @param {ModelPage['verdict']} verdict */
    function verdictBox(verdict) {
        const box = el('section', { class: `verdict verdict-${verdict.kind}` }, [
            el('div', { class: 'verdict-head' }, [el('span', { class: 'mark' }), el('h2', { text: verdict.headline })]),
            el('p', { text: verdict.detail }),
        ]);
        // Read out when it changes: the check takes a moment, and its
        // result is what the page is for.
        box.setAttribute('role', 'status');
        if (verdict.problems.length > 0) {
            const list = el('ul', { class: 'problems' });
            for (const problem of verdict.problems) {
                list.appendChild(el('li', { text: problem }));
            }
            if (verdict.more > 0) {
                list.appendChild(el('li', { text: `and ${verdict.more} more`, class: 'quiet' }));
            }
            box.appendChild(list);
        }
        return box;
    }

    /** @param {ModelPage} page */
    function render(page) {
        const children = [
            el('header', { class: 'model-head' }, [el('p', { class: 'kind', text: 'Saved model' }), el('h1', { text: page.title })]),
            verdictBox(page.verdict),
            el(
                'div',
                { class: 'actions' },
                page.actions.map((action) => button(action.label, action.id, action.primary)),
            ),
            terms(page.facts, 'facts-row'),
        ];
        if (page.signature) {
            children.push(el('section', {}, [el('h3', { text: page.signature.title }), terms(page.signature.rows)]));
        }
        if (page.origin) {
            const section = el('section', {}, [el('h3', { text: page.origin.title })]);
            if (page.origin.note) {
                section.appendChild(el('p', { class: 'quiet', text: page.origin.note }));
            }
            if (page.origin.rows.length > 0) {
                section.appendChild(terms(page.origin.rows));
            }
            const settings = pairs('Settings of the run', page.origin.settings);
            const results = pairs('Results of the run', page.origin.results);
            if (settings || results) {
                section.appendChild(el('div', { class: 'pairs-row' }, [settings, results]));
            }
            children.push(section);
        }
        const meaning = el('section', { class: 'meaning' }, [el('h3', { text: 'What a signature shows' })]);
        for (const line of page.meaning) {
            meaning.appendChild(el('p', { class: 'quiet', text: line }));
        }
        children.push(meaning);
        root.replaceChildren(...children);
    }

    window.addEventListener('message', (event) => {
        const message = event.data;
        if (message?.type === 'page') {
            // Kept by the editor, so the page comes back after a restart.
            vscode.setState(message.state);
            render(message.page);
        } else if (message?.type === 'problem') {
            const parts = [
                el('header', { class: 'model-head' }, [el('p', { class: 'kind', text: 'Saved model' }), el('h1', { text: String(message.title ?? '') })]),
                el('p', { class: message.waiting ? 'quiet' : 'problem', text: String(message.text) }),
            ];
            if (!message.waiting) {
                parts.push(el('div', { class: 'actions' }, [button('Try Again', 'verify')]));
            }
            root.replaceChildren(...parts);
        }
    });

    vscode.postMessage({ type: 'ready' });
})();
