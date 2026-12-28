/*
 * Zernel Launcher: Classic style
 * Copyright (C) 2026 Dyber, Inc.
 *
 * Two columns on glass. Left, a white pane: pinned apps, All Programs,
 * and search at the bottom. Right, on the glass itself: who is signed
 * in, places, and the lock and power buttons.
 *
 * Keyboard: type to search, Up and Down to move, Enter to open, Right
 * and Left to enter and leave All Programs, Tab to reach the places and
 * the buttons, Escape to step back and then close.
 */

import QtQuick
import QtQuick.Controls as QQC2
import QtQuick.Layouts

import org.kde.kirigami as Kirigami

FocusScope {
    id: menu

    property var launcher: null
    // 0: pinned apps, 1: all programs
    property int page: 0

    readonly property bool searching: search.text.length > 0
    readonly property ListView activeList: searching ? resultsList : (page === 0 ? pinnedList : allList)

    function reset() {
        search.clear();
        page = 0;
        pinnedList.currentIndex = 0;
        allList.currentIndex = 0;
        placesList.currentIndex = -1;
        search.take();
    }

    function trigger(list) {
        if (list.count > 0 && list.currentIndex >= 0) {
            list.model.trigger(list.currentIndex, "", null);
            launcher.close();
        }
    }

    // The next place in the list that is not a separator line.
    function nextPlace(from, step) {
        const places = launcher.places;
        let i = from + step;
        while (i >= 0 && i < places.length && places[i].separator) {
            i += step;
        }
        return i >= 0 && i < places.length ? i : from;
    }

    Keys.onEscapePressed: {
        if (searching) {
            search.clear();
        } else if (page === 1) {
            page = 0;
        } else {
            launcher.close();
        }
        search.take();
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 4
        spacing: 10

        // ------------------------------------------------ left: the white pane
        Rectangle {
            Layout.preferredWidth: 290
            Layout.fillHeight: true
            radius: 7
            color: "#ffffff"
            border.width: 1
            border.color: Qt.rgba(0, 0, 0, 0.15)

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 6

                StackLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    currentIndex: menu.searching ? 2 : menu.page

                    // pinned apps
                    ListView {
                        id: pinnedList

                        clip: true
                        spacing: 2
                        boundsBehavior: Flickable.StopAtBounds
                        model: menu.launcher ? menu.launcher.favoritesModel : null
                        delegate: AppRow {
                            onTriggered: menu.trigger(pinnedList)
                        }
                        QQC2.ScrollBar.vertical: QQC2.ScrollBar {}
                    }

                    // all programs
                    ListView {
                        id: allList

                        clip: true
                        boundsBehavior: Flickable.StopAtBounds
                        model: menu.launcher ? menu.launcher.allAppsModel : null
                        delegate: AppRow {
                            large: false
                            onTriggered: menu.trigger(allList)
                        }
                        QQC2.ScrollBar.vertical: QQC2.ScrollBar {}
                    }

                    // search results
                    Item {
                        ListView {
                            id: resultsList

                            anchors.fill: parent
                            clip: true
                            spacing: 2
                            boundsBehavior: Flickable.StopAtBounds
                            model: menu.launcher ? menu.launcher.resultsModel : null
                            delegate: AppRow {
                                searchResult: true
                                onTriggered: menu.trigger(resultsList)
                            }
                            onCountChanged: currentIndex = count > 0 ? 0 : -1
                            QQC2.ScrollBar.vertical: QQC2.ScrollBar {}
                        }

                        Text {
                            anchors.centerIn: parent
                            width: parent.width - 32
                            horizontalAlignment: Text.AlignHCenter
                            visible: resultsList.count === 0
                            text: i18n("Nothing found for \"%1\"", search.text)
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            color: "#3f5566"
                            font.pixelSize: 13
                        }
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    height: 1
                    color: "#c8d8e4"
                    visible: !menu.searching
                }

                // All Programs, or the way back from it
                Item {
                    id: pageToggle

                    Layout.fillWidth: true
                    height: 34
                    visible: !menu.searching
                    activeFocusOnTab: true

                    Accessible.role: Accessible.Button
                    Accessible.name: label.text
                    Accessible.onPressAction: menu.page = menu.page === 0 ? 1 : 0

                    KeyNavigation.tab: placesList
                    Keys.onPressed: event => {
                        if (event.key === Qt.Key_Space || event.key === Qt.Key_Return || event.key === Qt.Key_Enter) {
                            menu.page = menu.page === 0 ? 1 : 0;
                            event.accepted = true;
                        }
                    }

                    Rectangle {
                        anchors.fill: parent
                        radius: 5
                        visible: toggleMouse.containsMouse || pageToggle.activeFocus
                        border.width: 1
                        border.color: "#8cc9ea"
                        gradient: Gradient {
                            GradientStop { position: 0; color: "#e3f4fd" }
                            GradientStop { position: 1; color: "#c4e6f8" }
                        }
                    }

                    Kirigami.Icon {
                        id: chevron

                        anchors.verticalCenter: parent.verticalCenter
                        x: menu.page === 0 ? parent.width - width - 8 : 6
                        width: 16
                        height: 16
                        source: menu.page === 0 ? "go-next-symbolic" : "go-previous-symbolic"
                        isMask: true
                        color: "#10202e"
                    }

                    Text {
                        id: label

                        anchors.verticalCenter: parent.verticalCenter
                        x: menu.page === 0 ? 8 : chevron.x + chevron.width + 6
                        text: menu.page === 0 ? i18n("All Programs") : i18n("Back")
                        textFormat: Text.PlainText
                        color: "#10202e"
                        font.pixelSize: 14
                        font.weight: Font.DemiBold
                    }

                    MouseArea {
                        id: toggleMouse

                        anchors.fill: parent
                        hoverEnabled: true
                        onClicked: {
                            menu.page = menu.page === 0 ? 1 : 0;
                            search.take();
                        }
                    }
                }

                SearchBox {
                    id: search

                    Layout.fillWidth: true
                    focus: true
                    placeholder: i18n("Search programs and files")

                    KeyNavigation.tab: menu.searching ? placesList : pageToggle

                    onTextChanged: {
                        if (menu.launcher) {
                            menu.launcher.runnerModel.query = text;
                        }
                    }
                    onMoveDown: menu.activeList.incrementCurrentIndex()
                    onMoveUp: menu.activeList.decrementCurrentIndex()
                    onMoveRight: menu.page = 1
                    onMoveLeft: menu.page = 0
                    onAccepted: menu.trigger(menu.activeList)
                }
            }
        }

        // ------------------------------------------- right: on the glass
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 4

            Avatar {
                Layout.alignment: Qt.AlignHCenter
                Layout.topMargin: 6
                fullName: menu.launcher ? menu.launcher.user.fullName : ""
                loginName: menu.launcher ? menu.launcher.user.loginName : ""
            }

            Text {
                Layout.fillWidth: true
                Layout.topMargin: 10
                Layout.leftMargin: 8
                text: menu.launcher ? (menu.launcher.user.fullName || menu.launcher.user.loginName) : ""
                textFormat: Text.PlainText
                elide: Text.ElideRight
                color: "#ffffff"
                font.family: "Titillium Web"
                font.pixelSize: 15
                font.weight: Font.DemiBold
            }

            ListView {
                id: placesList

                Layout.fillWidth: true
                Layout.topMargin: 6
                implicitHeight: contentHeight
                interactive: false
                activeFocusOnTab: true
                currentIndex: -1
                model: menu.launcher ? menu.launcher.places : []

                KeyNavigation.tab: lockButton

                onActiveFocusChanged: {
                    if (activeFocus && currentIndex < 0) {
                        currentIndex = menu.nextPlace(-1, 1);
                    }
                }
                Keys.onUpPressed: currentIndex = menu.nextPlace(currentIndex, -1)
                Keys.onDownPressed: currentIndex = menu.nextPlace(currentIndex, 1)
                Keys.onPressed: event => {
                    if ((event.key === Qt.Key_Space || event.key === Qt.Key_Return || event.key === Qt.Key_Enter) && currentIndex >= 0) {
                        menu.launcher.open(model[currentIndex]);
                        event.accepted = true;
                    }
                }

                delegate: Item {
                    id: place

                    required property var modelData
                    required property int index

                    readonly property bool separator: modelData.separator === true

                    width: placesList.width
                    height: separator ? 13 : 33

                    Accessible.role: separator ? Accessible.Separator : Accessible.ListItem
                    Accessible.name: separator ? "" : modelData.label

                    Rectangle {
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        height: 1
                        visible: place.separator
                        color: Qt.rgba(1, 1, 1, 0.22)
                    }

                    Rectangle {
                        anchors.fill: parent
                        radius: 4
                        visible: !place.separator && (placeMouse.containsMouse || (placesList.activeFocus && place.ListView.isCurrentItem))
                        border.width: 1
                        border.color: Qt.rgba(1, 1, 1, 0.3)
                        gradient: Gradient {
                            GradientStop { position: 0; color: Qt.rgba(1, 1, 1, 0.22) }
                            GradientStop { position: 1; color: Qt.rgba(1, 1, 1, 0.08) }
                        }
                    }

                    Text {
                        anchors.left: parent.left
                        anchors.leftMargin: 9
                        anchors.right: parent.right
                        anchors.rightMargin: 6
                        anchors.verticalCenter: parent.verticalCenter
                        visible: !place.separator
                        text: place.separator ? "" : place.modelData.label
                        textFormat: Text.PlainText
                        elide: Text.ElideRight
                        color: "#ffffff"
                        font.pixelSize: 14
                    }

                    MouseArea {
                        id: placeMouse

                        anchors.fill: parent
                        enabled: !place.separator
                        hoverEnabled: true
                        onClicked: menu.launcher.open(place.modelData)
                    }
                }
            }

            Item {
                Layout.fillHeight: true
            }

            RowLayout {
                Layout.alignment: Qt.AlignRight
                Layout.bottomMargin: 2
                spacing: 6

                GlossButton {
                    id: lockButton

                    iconName: "system-lock-screen-symbolic"
                    label: i18n("Lock")
                    topColor: "#f6c35e"
                    bottomColor: "#b8780e"
                    KeyNavigation.tab: powerButton
                    onClicked: menu.launcher.system("lock-screen")
                }

                GlossButton {
                    id: powerButton

                    iconName: "system-shutdown-symbolic"
                    label: i18n("Shut down")
                    topColor: "#ef7a64"
                    bottomColor: "#a3231b"
                    KeyNavigation.tab: search
                    onClicked: menu.launcher.system("shutdown")
                }
            }
        }
    }
}
