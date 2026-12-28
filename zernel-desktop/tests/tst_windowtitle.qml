// Copyright (C) 2026 Dyber, Inc.
//
// Unit tests for the window title formatter used by the window frame and
// the taskbar. Run with:
//   QT_QPA_PLATFORM=offscreen qmltestrunner -input zernel-desktop/tests/
// (Debian: qt6-declarative-dev-tools, qml6-module-qttest)

import QtQuick
import QtTest

import "../lib/windowtitle.js" as WindowTitle

TestCase {
    name: "WindowTitle"

    function test_programComesFirst() {
        compare(WindowTitle.format("Home \u2014 Dolphin"), "Dolphin: Home");
        compare(WindowTitle.format("Appearance \u2014 System Settings"), "System Settings: Appearance");
        compare(WindowTitle.format("~ : bash \u2014 Konsole"), "Konsole: ~ : bash");
        compare(WindowTitle.format("Zernel \u2013 Mozilla Firefox"), "Mozilla Firefox: Zernel");
    }

    function test_programAloneIsUnchanged() {
        compare(WindowTitle.format("Dolphin"), "Dolphin");
        compare(WindowTitle.format("  Readiness Center  "), "Readiness Center");
        compare(WindowTitle.format("report.pdf - Viewer"), "report.pdf - Viewer");
    }

    function test_emptyTitles() {
        compare(WindowTitle.format(""), "");
        compare(WindowTitle.format(undefined), "");
        compare(WindowTitle.format(null), "");
    }

    function test_onlyTheLastDashSeparatesTheProgram() {
        compare(WindowTitle.format("notes \u2014 draft \u2014 Kate"), "Kate: notes - draft");
    }

    function test_noLongDashIsEverLeft() {
        const titles = [
            "Home \u2014 Dolphin",
            "Breaking \u2014 the long headline goes here - Chromium",
            "a\u2014b",
            "\u2014 Dolphin",
            "Dolphin \u2014",
            "one \u2014 two \u2014 three \u2014 four words that are far too long to be a program name"
        ];
        for (const title of titles) {
            verify(WindowTitle.format(title).indexOf("\u2014") === -1, title);
        }
    }

    function test_headlineWithItsOwnDashIsNotTakenForAProgram() {
        compare(WindowTitle.format("Breaking \u2014 the long headline goes here - Chromium"),
                "Breaking - the long headline goes here - Chromium");
        compare(WindowTitle.format("a\u2014b"), "a - b");
        compare(WindowTitle.format("\u2014 Dolphin"), "Dolphin");
    }

    function test_windowCounterStaysAtTheEnd() {
        compare(WindowTitle.format("Home \u2014 Dolphin <2>"), "Dolphin: Home <2>");
        compare(WindowTitle.format("Dolphin <3>"), "Dolphin <3>");
    }

    function test_shortDashInsideAWordSurvives() {
        compare(WindowTitle.format("Budget 2024\u20132026 \u2014 Kate"), "Kate: Budget 2024\u20132026");
    }
}
