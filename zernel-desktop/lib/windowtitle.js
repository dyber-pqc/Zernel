/*
 * Zernel window titles
 * Copyright (C) 2026 Dyber, Inc.
 *
 * Programs title their windows "Document, long dash, Program". Qt, GTK and
 * the browsers all build that string themselves, so it cannot be changed
 * in one place at the source. Zernel changes it where it draws it: title
 * bars and taskbar buttons show "Program: Document", and no long dash.
 *
 * This file is shared: the window frame and the taskbar each install a
 * copy. Keep it free of imports.
 */
.pragma library

// A program name is short and has no separators of its own. Anything else
// after the last dash is part of the document title, and stays where it is.
function looksLikeProgram(name) {
    return name.length > 0 && name.length <= 40
        && name.indexOf(" - ") === -1 && name.indexOf(": ") === -1;
}

// Long dashes become plain hyphens. A short dash is only replaced where it
// is used as a separator, with spaces around it, so "2024\u20132026" survives.
function plain(text) {
    return text.replace(/\s*[\u2014\u2015]\s*/g, " - ")
               .replace(/\s+\u2013\s+/g, " - ")
               .replace(/^[\s-]+|[\s-]+$/g, "");
}

// format("Home \u2014 Dolphin") gives "Dolphin: Home".
function format(caption) {
    var text = (caption === undefined || caption === null) ? "" : String(caption).trim();
    if (text === "") {
        return "";
    }

    // KWin numbers windows that share a title: "Home \u2014 Dolphin <2>".
    var counter = "";
    var counted = text.match(/^(.*\S)\s*(<\d+>)$/);
    if (counted) {
        text = counted[1];
        counter = " " + counted[2];
    }

    var cut = Math.max(text.lastIndexOf(" \u2014 "), text.lastIndexOf(" \u2013 "));
    if (cut > 0) {
        var doc = text.substring(0, cut).trim();
        var program = text.substring(cut + 3).trim();
        if (doc !== "" && looksLikeProgram(program)) {
            text = program + ": " + doc;
        }
    }

    return plain(text) + counter;
}
