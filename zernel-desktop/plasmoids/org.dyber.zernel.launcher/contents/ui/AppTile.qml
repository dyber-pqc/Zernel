/*
 * Zernel Launcher: one app in a grid (Modern style)
 * Copyright (C) 2026 Dyber, Inc.
 */

import QtQuick

import org.kde.kirigami as Kirigami

Item {
    id: tile

    required property var model
    required property int index

    signal triggered()

    readonly property bool current: GridView.isCurrentItem

    width: GridView.view ? GridView.view.cellWidth : 0
    height: GridView.view ? GridView.view.cellHeight : 0

    Accessible.role: Accessible.ListItem
    Accessible.name: tile.model.display || ""

    Rectangle {
        anchors.fill: parent
        anchors.margins: 3
        radius: 6
        visible: tile.current
        color: Qt.rgba(1, 1, 1, 0.14)
        border.width: 1
        border.color: Qt.rgba(1, 1, 1, 0.35)
    }

    Kirigami.Icon {
        id: icon

        anchors.top: parent.top
        anchors.topMargin: 10
        anchors.horizontalCenter: parent.horizontalCenter
        width: 40
        height: 40
        source: tile.model.decoration
    }

    Text {
        anchors.top: icon.bottom
        anchors.topMargin: 6
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 6
        horizontalAlignment: Text.AlignHCenter
        text: tile.model.display || ""
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
        maximumLineCount: 2
        elide: Text.ElideRight
        color: "#ffffff"
        font.pixelSize: 12
    }

    MouseArea {
        anchors.fill: parent
        hoverEnabled: true
        onEntered: tile.GridView.view.currentIndex = tile.index
        onClicked: tile.triggered()
    }
}
