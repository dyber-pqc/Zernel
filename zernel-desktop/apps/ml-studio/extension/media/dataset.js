// Copyright (C) 2026 Dyber, Inc.
// @ts-check

/**
 * The page of a data file, inside the web view of the editor: a summary of
 * the whole file, and under it a grid of its rows, a page at a time.
 *
 * It lays out what the extension sends (src/datasetPage.js and
 * src/rowsGrid.js decide what that is). The file is read by zernel, never
 * by this page. Every value from the file is put on the page as text.
 */
(function () {
    'use strict';

    /**
     * @typedef {import('../src/datasetPage').DatasetPage} DatasetPage
     * @typedef {import('../src/rowsGrid').RowsGrid} RowsGrid
     */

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

    // ------------------------------------------------------------ the grid

    // The grid is made once and kept while the summary above it comes and
    // goes, so that a button pressed keeps the focus while its page loads.
    /** @type {RowsGrid | null} */
    let grid = null;
    let busy = false;

    /**
     * @param {string} label
     * @param {() => number | null} target where pressing it leads
     */
    function pageButton(label, target) {
        const node = /** @type {HTMLButtonElement} */ (el('button', { text: label }));
        node.type = 'button';
        node.addEventListener('click', () => {
            const from = target();
            if (from !== null && !busy) {
                vscode.postMessage({ type: 'rows', from });
            }
        });
        return node;
    }

    const whereText = el('span', { class: 'where' });
    whereText.setAttribute('role', 'status');
    const firstButton = pageButton('First', () => grid?.first ?? null);
    const previousButton = pageButton('Previous', () => grid?.previous ?? null);
    const nextButton = pageButton('Next', () => grid?.next ?? null);
    const lastButton = pageButton('Last', () => grid?.last ?? null);
    const rowInput = /** @type {HTMLInputElement} */ (el('input'));
    rowInput.type = 'text';
    rowInput.inputMode = 'numeric';
    rowInput.placeholder = 'Row';
    rowInput.size = 9;
    const goButton = /** @type {HTMLButtonElement} */ (el('button', { text: 'Go' }));
    goButton.type = 'button';
    const goProblem = el('span', { class: 'go-problem' });
    goProblem.setAttribute('role', 'alert');
    const go = () => {
        if (busy) {
            return;
        }
        const text = rowInput.value.trim().replace(/[,\s]/g, '');
        const total = grid?.total ?? null;
        if (!/^\d{1,15}$/.test(text) || Number(text) < 1) {
            goProblem.textContent = 'A row number, from 1.';
            return;
        }
        goProblem.textContent = '';
        const row = Number(text);
        vscode.postMessage({ type: 'rows', from: total !== null && total > 0 && row > total ? total - 1 : row - 1 });
    };
    goButton.addEventListener('click', go);
    rowInput.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') {
            event.preventDefault();
            go();
        }
    });
    const pager = el('div', { class: 'pager' }, [
        firstButton,
        previousButton,
        whereText,
        nextButton,
        lastButton,
        el('span', { class: 'go' }, [el('label', {}, [document.createTextNode('Go to row '), rowInput]), goButton, goProblem]),
    ]);
    const gridBox = el('div', { class: 'grid-box' }, [el('p', { class: 'quiet', text: 'Reading the first rows.' })]);
    const gridNote = el('p', { class: 'quiet note' });
    const rowsSection = el('section', { class: 'rows-section' }, [el('h3', { text: 'Rows' }), pager, gridBox, gridNote]);
    const summaryBox = el('div', { class: 'summary' }, [el('p', { class: 'quiet', text: 'Reading the file.' })]);
    root.replaceChildren(summaryBox, rowsSection);

    function controls() {
        firstButton.disabled = busy || grid?.first === null || grid === null;
        previousButton.disabled = busy || grid?.previous === null || grid === null;
        nextButton.disabled = busy || grid?.next === null || grid === null;
        lastButton.disabled = busy || grid?.last === null || grid === null;
        goButton.disabled = busy;
    }

    /** @param {RowsGrid} shown */
    function renderGrid(shown) {
        grid = shown;
        busy = false;
        whereText.textContent = shown.where;
        gridNote.textContent = shown.note;
        controls();
        if (shown.rows.length === 0) {
            gridBox.replaceChildren(el('p', { class: 'quiet', text: shown.empty }));
            return;
        }
        const corner = el('th', { class: 'number', text: '#' });
        corner.setAttribute('scope', 'col');
        const head = el('tr', {}, [corner]);
        for (const name of shown.columns) {
            const th = el('th', { text: name, title: name });
            th.setAttribute('scope', 'col');
            head.appendChild(th);
        }
        const body = el('tbody');
        for (const row of shown.rows) {
            const number = el('th', { class: 'number', text: row.number });
            number.setAttribute('scope', 'row');
            const tr = el('tr', {}, [number]);
            for (const cell of row.cells) {
                if (cell.missing) {
                    const td = el('td', { class: 'none' }, [el('span', { class: 'sr', text: 'no value' })]);
                    tr.appendChild(td);
                } else {
                    tr.appendChild(el('td', { text: cell.text, title: cell.text.length > 40 ? cell.text : '' }));
                }
            }
            body.appendChild(tr);
        }
        const table = el('table', { class: 'grid' }, [el('thead', {}, [head]), body]);
        table.setAttribute('aria-label', 'Rows of the file');
        const scroller = el('div', { class: 'scroll rows' }, [table]);
        gridBox.replaceChildren(scroller);
        scroller.scrollTop = 0;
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
            el('div', { class: 'actions' }, [page.canOpen ? button('Open the file', 'openFile') : null, button('Read it again', 'again')]),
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

        summaryBox.replaceChildren(head, look, columns, counts ?? document.createTextNode(''));
    }

    window.addEventListener('message', (event) => {
        const message = event.data;
        if (message.type === 'dataset') {
            vscode.setState(message.state);
            render(message.page);
        } else if (message.type === 'reading') {
            const waiting = el('p', {
                class: 'quiet waiting',
                text: `Summarising ${message.file}. A large file takes a while: it is read from start to end. Its rows are below.`,
            });
            const before = summaryBox.querySelector('.waiting');
            if (before) {
                before.remove();
            }
            if (summaryBox.querySelector('.head')) {
                summaryBox.prepend(waiting);
            } else {
                summaryBox.replaceChildren(el('h1', { text: message.file }), waiting);
            }
        } else if (message.type === 'problem') {
            const problem = el('p', { class: 'problem', text: message.text });
            problem.setAttribute('role', 'alert');
            summaryBox.replaceChildren(el('h1', { text: message.file }), problem, el('div', { class: 'actions' }, [button('Try again', 'again')]));
        } else if (message.type === 'rows') {
            renderGrid(message.grid);
        } else if (message.type === 'rowsReading') {
            busy = true;
            controls();
            whereText.textContent = `Reading from row ${(Number(message.from) + 1).toLocaleString('en-US')}`;
        } else if (message.type === 'rowsProblem') {
            busy = false;
            controls();
            whereText.textContent = '';
            const problem = el('p', { class: 'problem', text: message.text });
            problem.setAttribute('role', 'alert');
            gridBox.replaceChildren(problem);
        }
    });

    vscode.postMessage({ type: 'ready' });
})();
