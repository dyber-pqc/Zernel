// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * Writes themes/zernel-lattice-light.json, the Zernel Lattice colour theme
 * of the editor, and checks that its text can be read.
 *
 *   node build-theme.js
 *
 * The colours are the Lattice Glass desktop's, from design/tokens.json
 * (themes.aeroLattice): dark blue window chrome, pale blue side panes,
 * white content. Edit this file, not the JSON.
 */

const fs = require('node:fs');
const path = require('node:path');

const c = {
    navy: '#0b3554', // window chrome: between the wallpaper's #0d4166 and #062640
    navyDeep: '#062640',
    chromeText: '#eaf6ff',
    chromeMuted: '#a9cbe3',
    pane: '#e4f2fb', // content.navPane, top
    paneDeep: '#c9e3f4', // content.navPane, bottom
    paneMid: '#d6eaf7',
    white: '#ffffff',
    text: '#12212e', // content.text
    muted: '#3f5566', // content.textMuted
    border: '#c8d8e4', // content.border
    borderStrong: '#a9c2d3',
    link: '#0b63a8', // content.link
    blue: '#1a74b8', // buttonPrimary, bottom
    blueMid: '#2a8fd6', // buttonPrimary, middle
    blueDark: '#155f99',
    select: '#bfe0f5',
    hover: '#d9ecf8',
    line: '#f1f8fd',
    ok: '#147a68', // status.ok #1fa58f, darkened to be read as text
    warn: '#8a5500', // status.warn #d9860b, darkened to be read as text
    bad: '#b02b17', // closeButton, bottom
};

const colors = {
    focusBorder: c.blueMid,
    foreground: c.text,
    disabledForeground: '#6a8496',
    descriptionForeground: c.muted,
    errorForeground: c.bad,
    'icon.foreground': c.muted,
    'selection.background': c.select,
    'textLink.foreground': c.link,
    'textLink.activeForeground': c.blueDark,
    'widget.border': c.border,
    'widget.shadow': '#06264033',
    'sash.hoverBorder': c.blueMid,

    'titleBar.activeBackground': c.navy,
    'titleBar.activeForeground': c.chromeText,
    'titleBar.inactiveBackground': '#24506f',
    'titleBar.inactiveForeground': c.chromeMuted,
    'titleBar.border': c.navyDeep,
    'menubar.selectionBackground': '#1d5a85',
    'menubar.selectionForeground': c.white,
    'menu.background': c.white,
    'menu.foreground': c.text,
    'menu.selectionBackground': c.select,
    'menu.selectionForeground': c.text,
    'menu.separatorBackground': c.border,
    'menu.border': c.borderStrong,
    'commandCenter.foreground': c.chromeText,
    'commandCenter.background': '#ffffff14',
    'commandCenter.border': '#ffffff33',

    'activityBar.background': c.paneDeep,
    'activityBar.foreground': c.text,
    'activityBar.inactiveForeground': c.muted,
    'activityBar.border': c.border,
    'activityBar.activeBorder': c.blue,
    'activityBarTop.background': c.paneDeep,
    'activityBarTop.foreground': c.text,
    'activityBarTop.inactiveForeground': c.muted,
    'activityBarTop.activeBorder': c.blue,
    'activityBarBadge.background': c.blue,
    'activityBarBadge.foreground': c.white,

    'sideBar.background': c.pane,
    'sideBar.foreground': c.text,
    'sideBar.border': c.border,
    'sideBarTitle.foreground': c.text,
    'sideBarTitle.background': c.paneDeep,
    'sideBarSectionHeader.background': c.paneMid,
    'sideBarSectionHeader.foreground': c.text,
    'sideBarSectionHeader.border': c.border,

    'list.hoverBackground': c.hover,
    'list.activeSelectionBackground': c.select,
    'list.activeSelectionForeground': c.text,
    'list.inactiveSelectionBackground': c.paneDeep,
    'list.inactiveSelectionForeground': c.text,
    'list.focusOutline': c.blueMid,
    'list.highlightForeground': c.link,
    'list.errorForeground': c.bad,
    'list.warningForeground': c.warn,
    'tree.indentGuidesStroke': c.borderStrong,

    'editorGroupHeader.tabsBackground': c.paneDeep,
    'editorGroupHeader.tabsBorder': c.border,
    'editorGroup.border': c.border,
    'tab.activeBackground': c.white,
    'tab.activeForeground': c.text,
    'tab.activeBorderTop': c.blue,
    'tab.inactiveBackground': c.paneDeep,
    'tab.inactiveForeground': c.muted,
    'tab.hoverBackground': c.pane,
    'tab.border': c.border,
    'tab.unfocusedActiveBorderTop': c.borderStrong,
    'breadcrumb.background': c.white,
    'breadcrumb.foreground': c.muted,
    'breadcrumb.focusForeground': c.text,
    'breadcrumb.activeSelectionForeground': c.link,

    'editor.background': c.white,
    'editor.foreground': c.text,
    'editorLineNumber.foreground': '#5f798b',
    'editorLineNumber.activeForeground': c.text,
    'editorCursor.foreground': c.blueDark,
    'editor.selectionBackground': c.select,
    'editor.inactiveSelectionBackground': '#dcecf7',
    'editor.selectionHighlightBackground': '#bfe0f580',
    'editor.wordHighlightBackground': '#d9ecf8',
    'editor.findMatchBackground': '#ffd78a',
    'editor.findMatchHighlightBackground': '#ffe9b8',
    'editor.lineHighlightBackground': c.line,
    'editor.lineHighlightBorder': '#00000000',
    'editorIndentGuide.background1': '#e3edf4',
    'editorIndentGuide.activeBackground1': c.borderStrong,
    'editorWhitespace.foreground': '#c8d8e4',
    'editorBracketMatch.background': '#bfe0f580',
    'editorBracketMatch.border': c.blueMid,
    'editorWidget.background': c.pane,
    'editorWidget.border': c.borderStrong,
    'editorHoverWidget.background': c.white,
    'editorHoverWidget.border': c.borderStrong,
    'editorSuggestWidget.background': c.white,
    'editorSuggestWidget.border': c.borderStrong,
    'editorSuggestWidget.selectedBackground': c.select,
    'editorError.foreground': c.bad,
    'editorWarning.foreground': c.warn,
    'editorInfo.foreground': c.blue,
    'editorGutter.addedBackground': '#1fa58f',
    'editorGutter.modifiedBackground': c.blueMid,
    'editorGutter.deletedBackground': c.bad,
    'scrollbarSlider.background': '#7f97a855',
    'scrollbarSlider.hoverBackground': '#5b738688',
    'scrollbarSlider.activeBackground': '#3f5566aa',
    'minimap.background': c.white,

    'panel.background': '#f6fafd',
    'panel.border': c.border,
    'panelTitle.activeForeground': c.text,
    'panelTitle.activeBorder': c.blue,
    'panelTitle.inactiveForeground': c.muted,
    'panelSectionHeader.background': c.paneMid,
    'terminal.background': '#f6fafd',
    'terminal.foreground': c.text,
    'terminalCursor.foreground': c.blueDark,
    'terminal.ansiBlack': '#12212e',
    'terminal.ansiRed': '#b02b17',
    'terminal.ansiGreen': '#147a68',
    'terminal.ansiYellow': '#8a5500',
    'terminal.ansiBlue': '#0b63a8',
    'terminal.ansiMagenta': '#7a3fa8',
    'terminal.ansiCyan': '#0d6f80',
    'terminal.ansiWhite': '#4f6b7d',
    'terminal.ansiBrightBlack': '#3f5566',
    'terminal.ansiBrightRed': '#c0391f',
    'terminal.ansiBrightGreen': '#147a68',
    'terminal.ansiBrightYellow': '#8a5500',
    'terminal.ansiBrightBlue': '#1a74b8',
    'terminal.ansiBrightMagenta': '#8648b8',
    'terminal.ansiBrightCyan': '#0d6f80',
    'terminal.ansiBrightWhite': '#3f5566',

    'statusBar.background': c.blue,
    'statusBar.foreground': c.white,
    'statusBar.border': c.blueDark,
    'statusBar.noFolderBackground': c.navy,
    'statusBar.debuggingBackground': '#8a5500',
    'statusBar.debuggingForeground': c.white,
    'statusBarItem.hoverBackground': '#ffffff2e',
    'statusBarItem.remoteBackground': c.navy,
    'statusBarItem.remoteForeground': c.chromeText,
    'statusBarItem.prominentBackground': c.blueDark,

    'button.background': c.blue,
    'button.foreground': c.white,
    'button.hoverBackground': c.blueDark,
    'button.secondaryBackground': '#dde4ea',
    'button.secondaryForeground': c.text,
    'button.secondaryHoverBackground': '#cfd9e1',
    'input.background': c.white,
    'input.foreground': c.text,
    'input.border': c.borderStrong,
    'input.placeholderForeground': '#5f798b',
    'inputOption.activeBorder': c.blueMid,
    'inputOption.activeBackground': c.select,
    'inputOption.activeForeground': c.text,
    'dropdown.background': c.white,
    'dropdown.border': c.borderStrong,
    'checkbox.background': c.white,
    'checkbox.border': c.borderStrong,
    'badge.background': c.blue,
    'badge.foreground': c.white,
    'progressBar.background': c.blueMid,
    'quickInput.background': c.white,
    'quickInput.foreground': c.text,
    'quickInputList.focusBackground': c.select,
    'quickInputList.focusForeground': c.text,
    'quickInputTitle.background': c.paneDeep,
    'pickerGroup.border': c.border,
    'pickerGroup.foreground': c.link,
    'notifications.background': c.white,
    'notifications.border': c.border,
    'notificationCenterHeader.background': c.paneDeep,
    'notificationsInfoIcon.foreground': c.blue,
    'notificationsWarningIcon.foreground': c.warn,
    'notificationsErrorIcon.foreground': c.bad,
    'welcomePage.tileBackground': c.pane,
    'walkThrough.embeddedEditorBackground': c.pane,
    'textBlockQuote.background': c.pane,
    'textBlockQuote.border': c.blueMid,
    'textCodeBlock.background': '#e8f1f8',
    'textPreformat.foreground': '#0b4a75',
    'textPreformat.background': '#e8f1f8',
    'keybindingLabel.background': '#e8f1f8',
    'keybindingLabel.border': c.borderStrong,
    'keybindingLabel.bottomBorder': c.borderStrong,
    'keybindingLabel.foreground': c.text,

    'testing.iconPassed': c.ok,
    'testing.iconFailed': c.bad,
    'charts.blue': c.blue,
    'charts.orange': '#a85400',
    'charts.yellow': c.warn,
    'charts.green': c.ok,
    'charts.red': c.bad,
    'charts.purple': '#7a3fa8',
    'charts.lines': c.borderStrong,
    'charts.foreground': c.text,
    'gitDecoration.modifiedResourceForeground': c.link,
    'gitDecoration.untrackedResourceForeground': c.ok,
    'gitDecoration.deletedResourceForeground': c.bad,
    'gitDecoration.ignoredResourceForeground': '#6a8496',

    'notebook.cellBorderColor': c.border,
    'notebook.focusedCellBorder': c.blueMid,
    'notebook.cellEditorBackground': '#f6fafd',
    'notebook.selectedCellBackground': c.line,
    'notebook.cellToolbarSeparator': c.border,
    'notebookStatusSuccessIcon.foreground': c.ok,
    'notebookStatusErrorIcon.foreground': c.bad,
};

/** @type {{scope: string[], settings: {foreground?: string, fontStyle?: string}}[]} */
const tokenColors = [
    { scope: ['comment', 'punctuation.definition.comment', 'string.quoted.docstring'], settings: { foreground: '#4f6b7d', fontStyle: 'italic' } },
    { scope: ['string', 'string.quoted', 'string.template'], settings: { foreground: '#a03d12' } },
    { scope: ['constant.numeric', 'constant.language', 'constant.character'], settings: { foreground: '#0a705a' } },
    { scope: ['keyword', 'storage', 'storage.type', 'keyword.control', 'keyword.operator.logical.python', 'keyword.operator.new'], settings: { foreground: '#0b63a8' } },
    { scope: ['keyword.operator', 'punctuation'], settings: { foreground: '#33485a' } },
    { scope: ['entity.name.function', 'support.function', 'meta.function-call.generic'], settings: { foreground: '#6b3fa0' } },
    { scope: ['entity.name.type', 'entity.name.class', 'support.type', 'support.class'], settings: { foreground: '#0d6f80' } },
    { scope: ['variable.parameter', 'variable.language'], settings: { foreground: '#7a4a00' } },
    { scope: ['variable', 'meta.definition.variable'], settings: { foreground: '#12212e' } },
    { scope: ['entity.name.tag', 'meta.tag'], settings: { foreground: '#0b63a8' } },
    { scope: ['entity.other.attribute-name'], settings: { foreground: '#7a4a00' } },
    { scope: ['support.constant', 'variable.other.constant'], settings: { foreground: '#0a705a' } },
    { scope: ['meta.decorator', 'entity.name.function.decorator', 'punctuation.definition.decorator'], settings: { foreground: '#8a2f6a' } },
    { scope: ['markup.heading', 'entity.name.section'], settings: { foreground: '#0b63a8', fontStyle: 'bold' } },
    { scope: ['markup.bold'], settings: { fontStyle: 'bold' } },
    { scope: ['markup.italic'], settings: { fontStyle: 'italic' } },
    { scope: ['markup.inline.raw', 'markup.fenced_code'], settings: { foreground: '#0b4a75' } },
    { scope: ['markup.inserted'], settings: { foreground: '#147a68' } },
    { scope: ['markup.deleted'], settings: { foreground: '#b02b17' } },
    { scope: ['invalid'], settings: { foreground: '#b02b17' } },
];

// ---------------------------------------------------------------- contrast

/** @param {string} hex */
function luminance(hex) {
    const [r, g, b] = [1, 3, 5]
        .map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
        .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/**
 * The contrast of two colours as WCAG defines it: 1 to 21.
 * @param {string} a
 * @param {string} b
 */
function contrast(a, b) {
    const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x);
    return (light + 0.05) / (dark + 0.05);
}

/**
 * Text and the surface it stands on. Each pair must reach 4.5 to 1.
 * Disabled controls are left out, as the guideline itself leaves them out.
 * @type {[string, string, string][]}
 */
const TEXT = [
    ['window title', colors['titleBar.activeForeground'], colors['titleBar.activeBackground']],
    ['side pane text', colors['sideBar.foreground'], colors['sideBar.background']],
    ['side pane small text', colors.descriptionForeground, colors['sideBar.background']],
    ['small text on a pane header', colors.descriptionForeground, c.paneDeep],
    ['inactive tab', colors['tab.inactiveForeground'], colors['tab.inactiveBackground']],
    ['editor text', colors['editor.foreground'], colors['editor.background']],
    ['line numbers', colors['editorLineNumber.foreground'], colors['editor.background']],
    ['status bar', colors['statusBar.foreground'], colors['statusBar.background']],
    ['button', colors['button.foreground'], colors['button.background']],
    ['button under the pointer', colors['button.foreground'], colors['button.hoverBackground']],
    ['second button', colors['button.secondaryForeground'], colors['button.secondaryBackground']],
    ['link', colors['textLink.foreground'], colors['editor.background']],
    ['link on a pane', colors['textLink.foreground'], c.pane],
    ['selected row', c.text, c.select],
    ['placeholder', colors['input.placeholderForeground'], c.white],
    ['passed', c.ok, c.white],
    ['warning', c.warn, c.white],
    ['failed', c.bad, c.white],
    ['passed on a pane', c.ok, c.pane],
    ['warning on a pane', c.warn, c.pane],
    ['failed on a pane', c.bad, c.pane],
    ['second chart line', colors['charts.orange'], c.white],
];
for (const token of tokenColors) {
    if (token.settings.foreground) {
        TEXT.push([`code: ${token.scope[0]}`, token.settings.foreground, c.white]);
    }
}
for (const [name, value] of Object.entries(colors)) {
    if (name.startsWith('terminal.ansi')) {
        TEXT.push([name, value, colors['terminal.background']]);
    }
}

function build() {
    const low = TEXT.map(([name, fg, bg]) => ({ name, fg, bg, ratio: contrast(fg, bg) })).filter((p) => p.ratio < 4.5);
    for (const p of low) {
        console.error(`too faint: ${p.name}, ${p.fg} on ${p.bg}, ${p.ratio.toFixed(2)} to 1`);
    }
    if (low.length > 0) {
        process.exitCode = 1;
        return;
    }
    const theme = {
        $schema: 'vscode://schemas/color-theme',
        name: 'Zernel Lattice',
        type: 'light',
        semanticHighlighting: true,
        colors,
        tokenColors,
    };
    const out = path.join(__dirname, 'themes', 'zernel-lattice-light.json');
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.writeFileSync(out, `${JSON.stringify(theme, null, 4)}\n`);
    console.log(`${path.relative(process.cwd(), out)}: ${Object.keys(colors).length} colours, ${TEXT.length} text pairs at 4.5 to 1 or better`);
}

if (require.main === module) {
    build();
}

module.exports = { TEXT, colors, contrast, tokenColors };
