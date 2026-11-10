/*
 * Zernel Launcher: one app or search result in a list
 * Copyright (C) 2026 Dyber, Inc.
 */

import QtQuick

import org.kde.kirigami as Kirigami

// Shared with the window frame and the taskbar. The package installs a
// copy next to this file (zernel-desktop/lib/windowtitle.js).
import "windowtitle.js" as WindowTitle

Item {
    id: row

    required property var model
    required property int index

    // large: icon with name and description, as in the pinned list.
    property bool large: true
    // onGlass: the list sits on dark glass, not on the white pane.
    property bool onGlass: false

    // searchResult: the row is a search result. A result can be an open
    // window, and its title then reads "Program: Document" as it does on
    // the taskbar. A file or folder keeps its name exactly as it is.
    property bool searchResult: false

    readonly property string title: {
        const text = row.model.display || "";
        if (!row.searchResult || String(row.model.url || "").indexOf("file:") === 0) {
            return text;
        }
        return WindowTitle.format(text);
    }

    signal triggered()

    readonly property bool current: ListView.isCurrentItem

    width: ListView.view ? ListView.view.width : 0
    height: large ? 46 : 34

    Accessible.role: Accessible.ListItem
    Accessible.name: row.title
    Accessible.description: row.model.description || ""

    Rectangle {
        anchors.fill: parent
        anchors.margins: 1
        radius: 5
        visible: row.current
        border.width: 1
        border.color: row.onGlass ? Qt.rgba(1, 1, 1, 0.35) : "#8cc9ea"
        gradient: Gradient {
            GradientStop { position: 0; color: row.onGlass ? Qt.rgba(1, 1, 1, 0.22) : "#e3f4fd" }
            GradientStop { position: 1; color: row.onGlass ? Qt.rgba(1, 1, 1, 0.10) : "#c4e6f8" }
        }
    }

    Kirigami.Icon {
        id: icon

        anchors.left: parent.left
        anchors.leftMargin: 8
        anchors.verticalCenter: parent.verticalCenter
        width: row.large ? 32 : 22
        height: width
        source: row.model.decoration
    }

    Column {
        anchors.left: icon.right
        anchors.leftMargin: 10
        anchors.right: parent.right
        anchors.rightMargin: 8
        anchors.verticalCenter: parent.verticalCenter

        Text {
            width: parent.width
            text: row.title
            textFormat: Text.PlainText
            elide: Text.ElideRight
            color: row.onGlass ? "#ffffff" : "#10202e"
            font.pixelSize: 14
            font.weight: row.large ? Font.DemiBold : Font.Normal
        }

        Text {
            width: parent.width
            visible: row.large && text.length > 0
            text: row.model.description || ""
            textFormat: Text.PlainText
            elide: Text.ElideRight
            color: row.onGlass ? "#c9dae6" : "#3f5566"
            font.pixelSize: 12
        }
    }

    MouseArea {
        anchors.fill: parent
        hoverEnabled: true
        onEntered: row.ListView.view.currentIndex = row.index
        onClicked: row.triggered()
    }
}
