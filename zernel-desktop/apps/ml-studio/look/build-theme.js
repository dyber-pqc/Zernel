// Copyright (C) 2026 Dyber, Inc.
// @ts-check
'use strict';

/**
 * Writes the colour themes of the editor into themes/, and checks that
 * the text of each can be read.
 *
 *   node build-theme.js
 *
 * The colours are the desktop's, from design/tokens.json:
 *
 * - Zernel Emerald (light), the theme of ML Studio in the apps doc and its
 *   mockup: deep green chrome, pale green panes, white content.
 * - Zernel Obsidian (dark): near-black content, amber for what is active,
 *   a violet tint where something is chosen.
 * - Zernel Lattice (light), the desktop's own: dark blue chrome, pale blue
 *   panes, white content.
 *
 * The editor follows the desktop: a light desktop gets Emerald, a dark one
 * Obsidian. Edit this file, not the JSON.
 */

const fs = require('node:fs');
const path = require('node:path');

/**
 * Every colour a theme is made of. One set for each theme: the theme is
 * the same function of them all.
 *
 * @typedef {Object} Palette
 * @property {string} name
 * @property {string} file
 * @property {'light' | 'dark'} type
 * @property {Record<string, string>} c
 */

/** @type {Palette} */
const LATTICE = {
    name: 'Zernel Lattice',
    file: 'zernel-lattice-light.json',
    type: 'light',
    c: {
        navy: '#0b3554', // window chrome: between the wallpaper's #0d4166 and #062640
        navyDeep: '#062640',
        chromeText: '#eaf6ff',
        chromeMuted: '#a9cbe3',
        chromeInactive: '#24506f',
        chromeSelect: '#1d5a85',
        pane: '#e4f2fb', // content.navPane, top
        paneDeep: '#c9e3f4', // content.navPane, bottom
        paneMid: '#d6eaf7',
        white: '#ffffff', // the content, white in a light theme
        onAccent: '#ffffff', // text on a button
        statusText: '#ffffff',
        text: '#12212e', // content.text
        muted: '#3f5566', // content.textMuted
        disabled: '#6a8496',
        border: '#c8d8e4', // content.border
        borderStrong: '#a9c2d3',
        link: '#0b63a8', // content.link
        blue: '#1a74b8', // buttonPrimary, bottom
        blueMid: '#2a8fd6', // buttonPrimary, middle
        blueDark: '#155f99',
        activeBorder: '#1a74b8',
        select: '#bfe0f5',
        selectFaint: '#bfe0f580',
        inactiveSelect: '#dcecf7',
        hover: '#d9ecf8',
        line: '#f1f8fd',
        lineNumber: '#5f798b',
        indent: '#e3edf4',
        whitespace: '#c8d8e4',
        find: '#ffd78a',
        findFaint: '#ffe9b8',
        added: '#1fa58f',
        shadow: '#06264033',
        slider: '#7f97a855',
        sliderHover: '#5b738688',
        sliderActive: '#3f5566aa',
        panel: '#f6fafd',
        statusBar: '#1a74b8',
        statusBarBorder: '#155f99',
        statusHover: '#ffffff2e',
        debugging: '#8a5500',
        secondary: '#dde4ea',
        secondaryHover: '#cfd9e1',
        code: '#e8f1f8',
        preformat: '#0b4a75',
        orange: '#a85400',
        purple: '#7a3fa8',
        ok: '#147a68', // status.ok #1fa58f, darkened to be read as text
        warn: '#8a5500', // status.warn #d9860b, darkened to be read as text
        bad: '#b02b17', // closeButton, bottom
        // Code.
        comment: '#4f6b7d',
        string: '#a03d12',
        number: '#0a705a',
        keyword: '#0b63a8',
        operator: '#33485a',
        function: '#6b3fa0',
        type: '#0d6f80',
        parameter: '#7a4a00',
        decorator: '#8a2f6a',
        // The terminal.
        ansiBlack: '#12212e',
        ansiRed: '#b02b17',
        ansiGreen: '#147a68',
        ansiYellow: '#8a5500',
        ansiBlue: '#0b63a8',
        ansiMagenta: '#7a3fa8',
        ansiCyan: '#0d6f80',
        ansiWhite: '#4f6b7d',
        ansiBrightBlack: '#3f5566',
        ansiBrightRed: '#c0391f',
        ansiBrightGreen: '#147a68',
        ansiBrightYellow: '#8a5500',
        ansiBrightBlue: '#1a74b8',
        ansiBrightMagenta: '#8648b8',
        ansiBrightCyan: '#0d6f80',
        ansiBrightWhite: '#3f5566',
    },
};

/** @type {Palette} */
const EMERALD = {
    name: 'Zernel Emerald',
    file: 'zernel-emerald-light.json',
    type: 'light',
    c: {
        ...LATTICE.c,
        navy: '#0b4a3a', // themes.emerald.wallpaper, top
        navyDeep: '#052b23',
        chromeText: '#e8fbf4',
        chromeMuted: '#a8d8c6',
        chromeInactive: '#21604f',
        chromeSelect: '#14634e',
        pane: '#eef7f3',
        paneDeep: '#d5ebe2',
        paneMid: '#e1eee9', // the mockup's headers
        text: '#0e2420', // themes.emerald.content.text
        muted: '#3c5650', // themes.emerald.content.textMuted
        disabled: '#6a8a80',
        border: '#d3e6df', // themes.emerald.content.border
        borderStrong: '#a9cbbd',
        link: '#0a6b52',
        blue: '#0f7a55', // appIcons.mlStudio #0f8a5f, darkened to carry white text
        blueMid: '#0f8a5f',
        blueDark: '#0a5e45',
        activeBorder: '#2fd6a8', // themes.emerald.accent
        select: '#c4ead9',
        selectFaint: '#c4ead980',
        inactiveSelect: '#dcf0e7',
        hover: '#dff2ea',
        line: '#f2faf7', // the mockup's cards, bottom
        lineNumber: '#5a7a70',
        indent: '#e3efe9',
        whitespace: '#c7ddd4',
        shadow: '#052b2333',
        slider: '#7fa89855',
        sliderHover: '#5b887888',
        sliderActive: '#3c5650aa',
        panel: '#f6fbf9',
        statusBar: '#0f7a55',
        statusBarBorder: '#0a5e45',
        secondary: '#dfe9e5',
        secondaryHover: '#cfdcd6',
        code: '#e8f3ee',
        preformat: '#0b4a3d', // status.pqc.fg
        comment: '#4c6b62',
        keyword: '#0a6b52',
        type: '#0d6f80',
        ansiBlack: '#0e2420',
        ansiBlue: '#0b63a8',
        ansiWhite: '#4c6b62',
        ansiBrightBlack: '#3c5650',
        ansiBrightWhite: '#3c5650',
    },
};

/** @type {Palette} */
const OBSIDIAN = {
    name: 'Zernel Obsidian',
    file: 'zernel-obsidian-dark.json',
    type: 'dark',
    c: {
        navy: '#0b0b11', // themes.obsidian.wallpaper, middle
        navyDeep: '#060609',
        chromeText: '#e8eef4',
        chromeMuted: '#a9b3c0',
        chromeInactive: '#15151d',
        chromeSelect: '#2a2d3c',
        pane: '#1a1c27', // themes.obsidian.content.surface
        paneDeep: '#15161f',
        paneMid: '#1f2230',
        white: '#12131a', // themes.obsidian.content.background
        onAccent: '#12131a', // dark text on amber, as the desktop's buttons have
        statusText: '#e8eef4',
        text: '#e8eef4', // themes.obsidian.content.text
        muted: '#a9b3c0', // themes.obsidian.content.textMuted
        disabled: '#6c7482',
        border: '#2a2d3c', // themes.obsidian.content.border
        borderStrong: '#3a3e52',
        link: '#ffb347', // themes.obsidian.accent
        blue: '#f2a53a', // buttonPrimary, middle
        blueMid: '#ffb347',
        blueDark: '#ffcf7a', // buttonPrimary, top: lighter is stronger on dark
        activeBorder: '#ffb347',
        select: '#3a3352', // the violet of the wallpaper's glow, dimmed
        selectFaint: '#3a335280',
        inactiveSelect: '#2a2838',
        hover: '#23253a',
        line: '#181a24',
        lineNumber: '#8a93a3',
        indent: '#23263a',
        whitespace: '#3a3e52',
        find: '#7a5200',
        findFaint: '#4a3205', // status.vulnerable.darkBg
        added: '#1fa58f',
        shadow: '#00000066',
        slider: '#a9b3c033',
        sliderHover: '#a9b3c055',
        sliderActive: '#a9b3c088',
        panel: '#15161f',
        statusBar: '#2a2140', // between the content and the wallpaper's violet
        statusBarBorder: '#15161f',
        statusHover: '#ffffff1f',
        debugging: '#7a4a00',
        secondary: '#2a2d3c',
        secondaryHover: '#3a3e52',
        code: '#1f2230',
        preformat: '#8ff0d6', // status.pqc.darkFg
        orange: '#ffb347',
        purple: '#c2a3ff',
        ok: '#4fd1b5',
        warn: '#ffd78a', // status.vulnerable.darkFg
        bad: '#ffb4a6', // status.blocked.darkFg
        comment: '#8a93a3',
        string: '#ffcf7a',
        number: '#8ff0d6',
        keyword: '#c2a3ff',
        operator: '#c4ccd6',
        function: '#7cc4ff',
        type: '#5fd7e8',
        parameter: '#ffb347',
        decorator: '#f59ad0',
        ansiBlack: '#3a3e52',
        ansiRed: '#ff8a75',
        ansiGreen: '#4fd1b5',
        ansiYellow: '#ffd78a',
        ansiBlue: '#7cc4ff',
        ansiMagenta: '#c2a3ff',
        ansiCyan: '#5fd7e8',
        ansiWhite: '#c4ccd6',
        ansiBrightBlack: '#8a93a3',
        ansiBrightRed: '#ffb4a6',
        ansiBrightGreen: '#8ff0d6',
        ansiBrightYellow: '#ffe3a8',
        ansiBrightBlue: '#a8d8ff',
        ansiBrightMagenta: '#dccbff',
        ansiBrightCyan: '#a0ecf5',
        ansiBrightWhite: '#e8eef4',
    },
};

/** The themes, the one a light desktop gets first. */
const PALETTES = [EMERALD, OBSIDIAN, LATTICE];

/** @param {Record<string, string>} c */
function colorsOf(c) {
    return {
        focusBorder: c.blueMid,
        foreground: c.text,
        disabledForeground: c.disabled,
        descriptionForeground: c.muted,
        errorForeground: c.bad,
        'icon.foreground': c.muted,
        'selection.background': c.select,
        'textLink.foreground': c.link,
        'textLink.activeForeground': c.blueDark,
        'widget.border': c.border,
        'widget.shadow': c.shadow,
        'sash.hoverBorder': c.blueMid,

        'titleBar.activeBackground': c.navy,
        'titleBar.activeForeground': c.chromeText,
        'titleBar.inactiveBackground': c.chromeInactive,
        'titleBar.inactiveForeground': c.chromeMuted,
        'titleBar.border': c.navyDeep,
        'menubar.selectionBackground': c.chromeSelect,
        'menubar.selectionForeground': '#ffffff',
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
        'activityBar.activeBorder': c.activeBorder,
        'activityBarTop.background': c.paneDeep,
        'activityBarTop.foreground': c.text,
        'activityBarTop.inactiveForeground': c.muted,
        'activityBarTop.activeBorder': c.activeBorder,
        'activityBarBadge.background': c.blue,
        'activityBarBadge.foreground': c.onAccent,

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
        'tab.activeBorderTop': c.activeBorder,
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
        'editorLineNumber.foreground': c.lineNumber,
        'editorLineNumber.activeForeground': c.text,
        'editorCursor.foreground': c.blueDark,
        'editor.selectionBackground': c.select,
        'editor.inactiveSelectionBackground': c.inactiveSelect,
        'editor.selectionHighlightBackground': c.selectFaint,
        'editor.wordHighlightBackground': c.hover,
        'editor.findMatchBackground': c.find,
        'editor.findMatchHighlightBackground': c.findFaint,
        'editor.lineHighlightBackground': c.line,
        'editor.lineHighlightBorder': '#00000000',
        'editorIndentGuide.background1': c.indent,
        'editorIndentGuide.activeBackground1': c.borderStrong,
        'editorWhitespace.foreground': c.whitespace,
        'editorBracketMatch.background': c.selectFaint,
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
        'editorGutter.addedBackground': c.added,
        'editorGutter.modifiedBackground': c.blueMid,
        'editorGutter.deletedBackground': c.bad,
        'scrollbarSlider.background': c.slider,
        'scrollbarSlider.hoverBackground': c.sliderHover,
        'scrollbarSlider.activeBackground': c.sliderActive,
        'minimap.background': c.white,

        'panel.background': c.panel,
        'panel.border': c.border,
        'panelTitle.activeForeground': c.text,
        'panelTitle.activeBorder': c.activeBorder,
        'panelTitle.inactiveForeground': c.muted,
        'panelSectionHeader.background': c.paneMid,
        'terminal.background': c.panel,
        'terminal.foreground': c.text,
        'terminalCursor.foreground': c.blueDark,
        'terminal.ansiBlack': c.ansiBlack,
        'terminal.ansiRed': c.ansiRed,
        'terminal.ansiGreen': c.ansiGreen,
        'terminal.ansiYellow': c.ansiYellow,
        'terminal.ansiBlue': c.ansiBlue,
        'terminal.ansiMagenta': c.ansiMagenta,
        'terminal.ansiCyan': c.ansiCyan,
        'terminal.ansiWhite': c.ansiWhite,
        'terminal.ansiBrightBlack': c.ansiBrightBlack,
        'terminal.ansiBrightRed': c.ansiBrightRed,
        'terminal.ansiBrightGreen': c.ansiBrightGreen,
        'terminal.ansiBrightYellow': c.ansiBrightYellow,
        'terminal.ansiBrightBlue': c.ansiBrightBlue,
        'terminal.ansiBrightMagenta': c.ansiBrightMagenta,
        'terminal.ansiBrightCyan': c.ansiBrightCyan,
        'terminal.ansiBrightWhite': c.ansiBrightWhite,

        'statusBar.background': c.statusBar,
        'statusBar.foreground': c.statusText,
        'statusBar.border': c.statusBarBorder,
        'statusBar.noFolderBackground': c.navy,
        'statusBar.debuggingBackground': c.debugging,
        'statusBar.debuggingForeground': '#ffffff',
        'statusBarItem.hoverBackground': c.statusHover,
        'statusBarItem.remoteBackground': c.navy,
        'statusBarItem.remoteForeground': c.chromeText,
        'statusBarItem.prominentBackground': c.blueDark,
        'statusBarItem.prominentForeground': c.onAccent,
        'statusBarItem.prominentHoverBackground': c.blue,

        'button.background': c.blue,
        'button.foreground': c.onAccent,
        'button.hoverBackground': c.blueDark,
        'button.secondaryBackground': c.secondary,
        'button.secondaryForeground': c.text,
        'button.secondaryHoverBackground': c.secondaryHover,
        'input.background': c.white,
        'input.foreground': c.text,
        'input.border': c.borderStrong,
        'input.placeholderForeground': c.lineNumber,
        'inputOption.activeBorder': c.blueMid,
        'inputOption.activeBackground': c.select,
        'inputOption.activeForeground': c.text,
        'dropdown.background': c.white,
        'dropdown.border': c.borderStrong,
        'checkbox.background': c.white,
        'checkbox.border': c.borderStrong,
        'badge.background': c.blue,
        'badge.foreground': c.onAccent,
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
        'textCodeBlock.background': c.code,
        'textPreformat.foreground': c.preformat,
        'textPreformat.background': c.code,
        'keybindingLabel.background': c.code,
        'keybindingLabel.border': c.borderStrong,
        'keybindingLabel.bottomBorder': c.borderStrong,
        'keybindingLabel.foreground': c.text,

        'testing.iconPassed': c.ok,
        'testing.iconFailed': c.bad,
        'charts.blue': c.blue,
        'charts.orange': c.orange,
        'charts.yellow': c.warn,
        'charts.green': c.ok,
        'charts.red': c.bad,
        'charts.purple': c.purple,
        'charts.lines': c.borderStrong,
        'charts.foreground': c.text,
        'gitDecoration.modifiedResourceForeground': c.link,
        'gitDecoration.untrackedResourceForeground': c.ok,
        'gitDecoration.deletedResourceForeground': c.bad,
        'gitDecoration.ignoredResourceForeground': c.disabled,

        'notebook.cellBorderColor': c.border,
        'notebook.focusedCellBorder': c.blueMid,
        'notebook.cellEditorBackground': c.panel,
        'notebook.selectedCellBackground': c.line,
        'notebook.cellToolbarSeparator': c.border,
        'notebookStatusSuccessIcon.foreground': c.ok,
        'notebookStatusErrorIcon.foreground': c.bad,
    };
}

/**
 * @param {Record<string, string>} c
 * @returns {{scope: string[], settings: {foreground?: string, fontStyle?: string}}[]}
 */
function tokenColorsOf(c) {
    return [
        { scope: ['comment', 'punctuation.definition.comment', 'string.quoted.docstring'], settings: { foreground: c.comment, fontStyle: 'italic' } },
        { scope: ['string', 'string.quoted', 'string.template'], settings: { foreground: c.string } },
        { scope: ['constant.numeric', 'constant.language', 'constant.character'], settings: { foreground: c.number } },
        { scope: ['keyword', 'storage', 'storage.type', 'keyword.control', 'keyword.operator.logical.python', 'keyword.operator.new'], settings: { foreground: c.keyword } },
        { scope: ['keyword.operator', 'punctuation'], settings: { foreground: c.operator } },
        { scope: ['entity.name.function', 'support.function', 'meta.function-call.generic'], settings: { foreground: c.function } },
        { scope: ['entity.name.type', 'entity.name.class', 'support.type', 'support.class'], settings: { foreground: c.type } },
        { scope: ['variable.parameter', 'variable.language'], settings: { foreground: c.parameter } },
        { scope: ['variable', 'meta.definition.variable'], settings: { foreground: c.text } },
        { scope: ['entity.name.tag', 'meta.tag'], settings: { foreground: c.keyword } },
        { scope: ['entity.other.attribute-name'], settings: { foreground: c.parameter } },
        { scope: ['support.constant', 'variable.other.constant'], settings: { foreground: c.number } },
        { scope: ['meta.decorator', 'entity.name.function.decorator', 'punctuation.definition.decorator'], settings: { foreground: c.decorator } },
        { scope: ['markup.heading', 'entity.name.section'], settings: { foreground: c.keyword, fontStyle: 'bold' } },
        { scope: ['markup.bold'], settings: { fontStyle: 'bold' } },
        { scope: ['markup.italic'], settings: { fontStyle: 'italic' } },
        { scope: ['markup.inline.raw', 'markup.fenced_code'], settings: { foreground: c.preformat } },
        { scope: ['markup.inserted'], settings: { foreground: c.ok } },
        { scope: ['markup.deleted'], settings: { foreground: c.bad } },
        { scope: ['invalid'], settings: { foreground: c.bad } },
    ];
}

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
 * Text and the surface it stands on, for one theme. Each pair must reach
 * 4.5 to 1. Disabled controls are left out, as the guideline itself
 * leaves them out.
 * @param {Record<string, string>} c
 * @param {Record<string, string>} colors
 * @param {{settings: {foreground?: string}, scope: string[]}[]} tokenColors
 * @param {'light' | 'dark'} type
 * @returns {[string, string, string][]}
 */
function textOf(c, colors, tokenColors, type) {
    /** @type {[string, string, string][]} */
    const pairs = [
        ['window title', colors['titleBar.activeForeground'], colors['titleBar.activeBackground']],
        ['side pane text', colors['sideBar.foreground'], colors['sideBar.background']],
        ['side pane small text', colors.descriptionForeground, colors['sideBar.background']],
        ['small text on a pane header', colors.descriptionForeground, c.paneDeep],
        ['inactive tab', colors['tab.inactiveForeground'], colors['tab.inactiveBackground']],
        ['editor text', colors['editor.foreground'], colors['editor.background']],
        ['line numbers', colors['editorLineNumber.foreground'], colors['editor.background']],
        ['status bar', colors['statusBar.foreground'], colors['statusBar.background']],
        ['marked item in the status bar (Restricted Mode)', colors['statusBarItem.prominentForeground'], colors['statusBarItem.prominentBackground']],
        ['marked item under the pointer', colors['statusBarItem.prominentForeground'], colors['statusBarItem.prominentHoverBackground']],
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
        ['code in text', colors['textPreformat.foreground'], colors['textPreformat.background']],
    ];
    for (const token of tokenColors) {
        if (token.settings.foreground) {
            pairs.push([`code: ${token.scope[0]}`, token.settings.foreground, c.white]);
        }
    }
    for (const [name, value] of Object.entries(colors)) {
        // Black on a dark terminal is the background's own colour by
        // design, as white is on a light one.
        if (name.startsWith('terminal.ansi') && !(type === 'dark' && name === 'terminal.ansiBlack')) {
            pairs.push([name, value, colors['terminal.background']]);
        }
    }
    return pairs;
}

/**
 * Everything of one theme.
 * @param {Palette} palette
 */
function themeOf(palette) {
    const colors = colorsOf(palette.c);
    const tokenColors = tokenColorsOf(palette.c);
    return { name: palette.name, file: palette.file, type: palette.type, colors, tokenColors, TEXT: textOf(palette.c, colors, tokenColors, palette.type) };
}

const THEMES = PALETTES.map(themeOf);

function build() {
    let faint = 0;
    for (const theme of THEMES) {
        for (const [name, fg, bg] of theme.TEXT) {
            const ratio = contrast(fg, bg);
            if (ratio < 4.5) {
                console.error(`${theme.name}: too faint: ${name}, ${fg} on ${bg}, ${ratio.toFixed(2)} to 1`);
                faint += 1;
            }
        }
    }
    if (faint > 0) {
        process.exitCode = 1;
        return;
    }
    for (const theme of THEMES) {
        const json = {
            $schema: 'vscode://schemas/color-theme',
            name: theme.name,
            type: theme.type,
            semanticHighlighting: true,
            colors: theme.colors,
            tokenColors: theme.tokenColors,
        };
        const out = path.join(__dirname, 'themes', theme.file);
        fs.mkdirSync(path.dirname(out), { recursive: true });
        fs.writeFileSync(out, `${JSON.stringify(json, null, 4)}
`);
        console.log(`${path.relative(process.cwd(), out)}: ${Object.keys(theme.colors).length} colours, ${theme.TEXT.length} text pairs at 4.5 to 1 or better`);
    }
}

if (require.main === module) {
    build();
}

module.exports = { THEMES, contrast };
