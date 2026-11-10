/*
 * Zernel Launcher: the search field, a white pill
 * Copyright (C) 2026 Dyber, Inc.
 */

import QtQuick

import org.kde.kirigami as Kirigami

FocusScope {
    id: box

    property alias text: input.text
    property string placeholder

    // Arrow keys move through the list or grid beside the field. Left and
    // right only do so while the field is empty, so they still edit text.
    signal moveUp()
    signal moveDown()
    signal moveLeft()
    signal moveRight()
    signal accepted()

    function clear() {
        input.text = "";
    }

    function take() {
        input.forceActiveFocus();
    }

    implicitHeight: 36

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: "#ffffff"
        border.width: input.activeFocus ? 2 : 1
        border.color: input.activeFocus ? "#33c9ff" : "#c8d8e4"
    }

    Kirigami.Icon {
        id: glass

        anchors.left: parent.left
        anchors.leftMargin: 14
        anchors.verticalCenter: parent.verticalCenter
        width: 16
        height: 16
        source: "search-symbolic"
        isMask: true
        color: "#3f5566"
    }

    TextInput {
        id: input

        anchors.left: glass.right
        anchors.leftMargin: 8
        anchors.right: parent.right
        anchors.rightMargin: 14
        anchors.verticalCenter: parent.verticalCenter

        focus: true
        clip: true
        selectByMouse: true
        color: "#10202e"
        selectionColor: "#2a8fd6"
        selectedTextColor: "#ffffff"
        font.pixelSize: 14

        Accessible.role: Accessible.EditableText
        Accessible.name: box.placeholder
        Accessible.searchEdit: true

        Keys.onUpPressed: box.moveUp()
        Keys.onDownPressed: box.moveDown()
        Keys.onLeftPressed: event => {
            if (text.length === 0) {
                box.moveLeft();
            } else {
                event.accepted = false;
            }
        }
        Keys.onRightPressed: event => {
            if (text.length === 0) {
                box.moveRight();
            } else {
                event.accepted = false;
            }
        }
        onAccepted: box.accepted()
    }

    Text {
        anchors.fill: input
        verticalAlignment: Text.AlignVCenter
        visible: input.text.length === 0
        text: box.placeholder
        textFormat: Text.PlainText
        elide: Text.ElideRight
        color: "#5d7283"
        font.pixelSize: 14
    }
}
