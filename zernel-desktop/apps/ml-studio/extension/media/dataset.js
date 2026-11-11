// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * The summary of a data file, inside the web view of the editor.
 *
 * It lays out what the extension sends (src/datasetPage.js decides what
 * that is). The file is read by zernel, never by this page. Every value
 * from the file is put on the page as text.
 */
(function () {
    'use strict';

    /** @typedef {import('../src/datasetPage').DatasetPage} DatasetPage */

    // @ts-ignore: provided by the editor inside a web view
    const vscode = acquireVsCodeApi();
    const root = /** @type {HTMLElement} */ (document.getElementById('dataset'));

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
     * @param {string} type the message it sends
     */
    function button(label, type) {
        const node = /** @type {HTMLButtonElement} */ (el('button', { text: label }));
        node.type = 'button';
        node.addEventListener('click', () => vscode.postMessage({ type }));
        return node;
    }

    /**
     * @param {string[]} headings
     * @param {string[][]} rows
     * @param {number[]} numeric the columns set as figures
     */
    function table(headings, rows, numeric) {
        const head = el('tr');
        headings.forEach((heading, i) => {
            const th = el('th', { text: heading, class: numeric.includes(i) ? 'value' : '' });
            th.setAttribute('scope', 'col');
            head.appendChild(th);
        });
        const body = el('tbody');
        for (const row of rows) {
            const tr = el('tr');
            row.forEach((cell, i) => {
                const td = el(i === 0 ? 'th' : 'td', { text: cell, class: numeric.includes(i) ? 'value' : '' });
                if (i === 0) {
                    td.setAttribute('scope', 'row');
                }
                tr.appendChild(td);
            });
            body.appendChild(tr);
        }
        return el('table', {}, [el('thead', {}, [head]), body]);
    }

    /** @param {DatasetPage['counted'][number]} column */
    function bars(column) {
        const list = el('div', { class: 'bars' });
        list.setAttribute('role', 'list');
        for (const bar of column.bars) {
            const fill = el('span', { class: 'fill' });
            fill.style.width = `${Math.max(0.5, bar.share * 100)}%`;
            const row = el('div', { class: 'bar' }, [
                el('span', { class: 'bar-name', text: bar.value, title: bar.value }),
                el('span', { class: 'track' }, [fill]),
                el('span', { class: 'bar-count', text: `${bar.count} (${bar.shareText})` }),
            ]);
            row.setAttribute('role', 'listitem');
            list.appendChild(row);
        }
        return list;
    }

    /** @param {DatasetPage} page */
    function render(page) {
        document.title = page.title;

        const facts = el('dl', { class: 'facts' });
        for (const [label, value] of page.facts) {
            facts.appendChild(el('div', {}, [el('dt', { text: label }), el('dd', { text: value, title: value })]));
        }
        const head = el('section', { class: 'head' }, [
            el('div', { class: 'title' }, [el('h1', { text: page.title })]),
            el('div', { class: 'id', text: page.folder }),
            facts,
            el('div', { class: 'actions' }, [button('Open the file', 'openFile'), button('Read it again', 'again')]),
        ]);

        const look = el('section', {}, [el('h3', { text: 'Worth a look' })]);
        if (page.findings.length === 0) {
            look.appendChild(el('p', { class: 'quiet', text: page.findingsEmpty }));
        } else {
            const list = el('ul', { class: 'findings' });
            for (const finding of page.findings) {
                list.appendChild(el('li', { text: finding }));
            }
            look.appendChild(list);
        }

        const columns = el('section', {}, [el('h3', { text: 'Columns' })]);
        if (page.columns.length === 0) {
            columns.appendChild(el('p', { class: 'quiet', text: 'The file has no columns.' }));
        } else {
            columns.appendChild(
                el('div', { class: 'scroll' }, [
                    table(
                        ['Column', 'Kind', 'Missing', 'Different values', 'Values'],
                        page.columns.map((c) => [c.name, c.kind, c.missing, c.distinct, c.values]),
                        [2, 3],
                    ),
                ]),
            );
        }

        /** @type {HTMLElement | null} */
        let counts = null;
        if (page.counted.length > 0) {
            const select = /** @type {HTMLSelectElement} */ (el('select'));
            select.setAttribute('aria-label', 'Column');
            for (const column of page.counted) {
                const option = /** @type {HTMLOptionElement} */ (el('option', { text: column.name }));
                option.value = column.name;
                option.selected = column.name === page.countedFirst;
                select.appendChild(option);
            }
            const holder = el('div');
            const show = () => {
                const column = page.counted.find((c) => c.name === select.value) ?? page.counted[0];
                holder.replaceChildren(bars(column));
            };
            select.addEventListener('change', show);
            show();
            counts = el('section', {}, [
                el('h3', { text: 'How often each value appears' }),
                el('p', { class: 'pick' }, [document.createTextNode('In column '), select]),
                holder,
                el('p', {
                    class: 'quiet note',
                    text: 'Shares are of the rows that have a value. Only columns with few different values are offered here.',
                }),
            ]);
        }

        const preview = el('section', {}, [el('h3', { text: 'Rows' })]);
        if (page.preview.rows.length === 0) {
            preview.appendChild(el('p', { class: 'quiet', text: 'There are no rows to show.' }));
        } else {
            preview.appendChild(el('div', { class: 'scroll rows' }, [table(page.preview.names, page.preview.rows, [])]));
            preview.appendChild(el('p', { class: 'quiet note', text: page.preview.note }));
        }

        root.replaceChildren(head, look, columns, counts ?? document.createTextNode(''), preview);
    }

    window.addEventListener('message', (event) => {
        const message = event.data;
        if (message.type === 'dataset') {
            vscode.setState(message.state);
            render(message.page);
        } else if (message.type === 'reading') {
            const waiting = el('p', {
                class: 'quiet',
                text: `Reading ${message.file}. A large file takes a while: it is read from start to end.`,
            });
            if (root.querySelector('.head')) {
                root.prepend(waiting);
            } else {
                root.replaceChildren(waiting);
            }
        } else if (message.type === 'problem') {
            const problem = el('p', { class: 'problem', text: message.text });
            problem.setAttribute('role', 'alert');
            root.replaceChildren(el('h1', { text: message.file }), problem, el('div', { class: 'actions' }, [button('Try again', 'again')]));
        }
    });

    vscode.postMessage({ type: 'ready' });
})();
