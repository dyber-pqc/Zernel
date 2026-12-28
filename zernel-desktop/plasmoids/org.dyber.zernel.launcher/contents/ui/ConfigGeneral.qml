/*
 * Zernel Launcher: settings page
 * Copyright (C) 2026 Dyber, Inc.
 *
 * Taskbar style rebuilds the whole taskbar, so it is applied at once and
 * not with the dialog's Apply button.
 */

import QtQuick
import QtQuick.Controls as QQC2
import QtQuick.Layouts

import org.kde.kcmutils as KCM
import org.kde.kirigami as Kirigami
import org.kde.plasma.plasma5support as P5Support

KCM.SimpleKCM {
    id: page

    property string cfg_mode
    property string cfg_modeDefault
    property var cfg_favorites
    property var cfg_favoritesDefault
    property bool cfg_favoritesPortedToKAstats
    property bool cfg_favoritesPortedToKAstatsDefault

    // What "zernel-glass" has in effect now: "glass" or "solid".
    readonly property string glassQuery: "kreadconfig6 --file zernelrc --group Glass --key effective --default glass"
    property bool solid: false

    P5Support.DataSource {
        id: runner

        engine: "executable"
        connectedSources: [page.glassQuery]
        onNewData: (source, data) => {
            if (source === page.glassQuery) {
                page.solid = String(data["stdout"]).trim() === "solid";
            }
            disconnectSource(source);
        }
    }

    Kirigami.FormLayout {
        QQC2.RadioButton {
            Kirigami.FormData.label: i18n("Taskbar style:")
            text: i18n("Classic Glass")
            checked: page.cfg_mode !== "modern"
            onClicked: runner.connectSource("setsid -f zernel-taskbar-style classic")
        }

        QQC2.Label {
            Layout.maximumWidth: Kirigami.Units.gridUnit * 22
            text: i18n("Orb at the left, labeled windows, two-column launcher.")
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            opacity: 0.75
        }

        QQC2.RadioButton {
            text: i18n("Modern Centered")
            checked: page.cfg_mode === "modern"
            onClicked: runner.connectSource("setsid -f zernel-taskbar-style modern")
        }

        QQC2.Label {
            Layout.maximumWidth: Kirigami.Units.gridUnit * 22
            text: i18n("Centered launcher and icons, same glass.")
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            opacity: 0.75
        }

        Item {
            Kirigami.FormData.isSection: true
        }

        QQC2.Label {
            Layout.maximumWidth: Kirigami.Units.gridUnit * 22
            text: i18n("Changing the style rebuilds the taskbar and closes this window. Widgets you added to the taskbar yourself are not kept.")
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }

        Item {
            Kirigami.FormData.isSection: true
        }

        QQC2.CheckBox {
            Kirigami.FormData.label: i18n("Glass:")
            text: i18n("Reduce transparency")
            checked: page.solid
            onToggled: {
                page.solid = checked;
                runner.connectSource("zernel-glass " + (checked ? "off" : "on"));
            }
        }

        QQC2.Label {
            Layout.maximumWidth: Kirigami.Units.gridUnit * 22
            text: i18n("Draws the taskbar, menus and window frames in solid tints, without blur. Easier to read, and lighter on slow graphics.")
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            opacity: 0.75
        }
    }
}
