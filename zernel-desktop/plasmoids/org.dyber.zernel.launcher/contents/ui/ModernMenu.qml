/*
 * Zernel Launcher: Modern style
 * Copyright (C) 2026 Dyber, Inc.
 *
 * One centered sheet of glass: search at the top, a grid of pinned apps,
 * recently used items, and the signed-in person with lock and power at
 * the bottom.
 *
 * Keyboard: type to search, arrows to move through the grid or the
 * results, Enter to open, Tab to reach "All apps" and the buttons, Escape
 * to step back and then close.
 */

import QtQuick
import QtQuick.Controls as QQC2
import QtQuick.Layouts

FocusScope {
    id: menu

    property var launcher: null
    property bool allApps: false

    readonly property bool searching: search.text.length > 0
    readonly property var activeView: searching ? resultsList : (allApps ? allGrid : pinnedGrid)

    function reset() {
        search.clear();
        allApps = false;
        pinnedGrid.currentIndex = 0;
        allGrid.currentIndex = 0;
        search.take();
    }

    function trigger(view) {
        if (view.count > 0 && view.currentIndex >= 0) {
            view.model.trigger(view.currentIndex, "", null);
            launcher.close();
        }
    }

    Keys.onEscapePressed: {
        if (searching) {
            search.clear();
        } else if (allApps) {
            allApps = false;
        } else {
            launcher.close();
        }
        search.take();
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 22
        spacing: 14

        SearchBox {
            id: search

            Layout.fillWidth: true
            implicitHeight: 42
            focus: true
            placeholder: i18n("Search apps and files")

            KeyNavigation.tab: menu.searching ? lockButton : allAppsLink

            onTextChanged: {
                if (menu.launcher) {
                    menu.launcher.runnerModel.query = text;
                }
            }
            onMoveDown: menu.searching ? resultsList.incrementCurrentIndex() : menu.activeView.moveCurrentIndexDown()
            onMoveUp: menu.searching ? resultsList.decrementCurrentIndex() : menu.activeView.moveCurrentIndexUp()
            onMoveLeft: menu.activeView.moveCurrentIndexLeft()
            onMoveRight: menu.activeView.moveCurrentIndexRight()
            onAccepted: menu.trigger(menu.activeView)
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.topMargin: 4

            Text {
                Layout.fillWidth: true
                text: menu.searching ? i18n("Results") : (menu.allApps ? i18n("All apps") : i18n("Pinned"))
                textFormat: Text.PlainText
                color: "#ffffff"
                font.family: "Titillium Web"
                font.pixelSize: 16
                font.weight: Font.DemiBold
            }

            Text {
                id: allAppsLink

                visible: !menu.searching
                text: menu.allApps ? i18n("Back") : i18n("All apps")
                textFormat: Text.PlainText
                color: linkMouse.containsMouse || activeFocus ? "#ffffff" : "#9fe3ff"
                font.pixelSize: 13
                font.underline: true
                activeFocusOnTab: true

                Accessible.role: Accessible.Link
                Accessible.name: text
                Accessible.onPressAction: menu.allApps = !menu.allApps

                KeyNavigation.tab: lockButton
                Keys.onPressed: event => {
                    if (event.key === Qt.Key_Space || event.key === Qt.Key_Return || event.key === Qt.Key_Enter) {
                        menu.allApps = !menu.allApps;
                        event.accepted = true;
                    }
                }

                MouseArea {
                    id: linkMouse

                    anchors.fill: parent
                    anchors.margins: -4
                    hoverEnabled: true
                    onClicked: {
                        menu.allApps = !menu.allApps;
                        search.take();
                    }
                }
            }
        }

        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: menu.searching ? 2 : (menu.allApps ? 1 : 0)

            // pinned apps, then recently used
            ColumnLayout {
                spacing: 14

                GridView {
                    id: pinnedGrid

                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.min(contentHeight, cellHeight * 3)
                    clip: true
                    cellWidth: Math.floor(width / 6)
                    cellHeight: 92
                    boundsBehavior: Flickable.StopAtBounds
                    model: menu.launcher ? menu.launcher.favoritesModel : null
                    delegate: AppTile {
                        onTriggered: menu.trigger(pinnedGrid)
                    }
                }

                Text {
                    Layout.fillWidth: true
                    visible: recent.count > 0
                    text: i18n("Recently used")
                    textFormat: Text.PlainText
                    color: "#ffffff"
                    font.family: "Titillium Web"
                    font.pixelSize: 16
                    font.weight: Font.DemiBold
                }

                GridLayout {
                    Layout.fillWidth: true
                    columns: 2
                    columnSpacing: 10
                    rowSpacing: 10
                    visible: recent.count > 0

                    Repeater {
                        id: recent

                        model: menu.launcher ? menu.launcher.recentModel : null

                        delegate: Rectangle {
                            id: card

                            required property var model
                            required property int index

                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            implicitHeight: 52
                            visible: index < 4
                            radius: 6
                            color: Qt.rgba(1, 1, 1, cardMouse.containsMouse ? 0.18 : 0.10)
                            border.width: 1
                            border.color: Qt.rgba(1, 1, 1, 0.18)

                            Accessible.role: Accessible.Button
                            Accessible.name: card.model.display || ""

                            Column {
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.margins: 12
                                anchors.verticalCenter: parent.verticalCenter

                                Text {
                                    width: parent.width
                                    text: card.model.display || ""
                                    textFormat: Text.PlainText
                                    elide: Text.ElideRight
                                    color: "#ffffff"
                                    font.pixelSize: 13
                                    font.weight: Font.DemiBold
                                }

                                Text {
                                    width: parent.width
                                    visible: text.length > 0
                                    text: card.model.description || ""
                                    textFormat: Text.PlainText
                                    elide: Text.ElideMiddle
                                    color: "#c9dae6"
                                    font.pixelSize: 12
                                }
                            }

                            MouseArea {
                                id: cardMouse

                                anchors.fill: parent
                                hoverEnabled: true
                                onClicked: {
                                    menu.launcher.recentModel.trigger(card.index, "", null);
                                    menu.launcher.close();
                                }
                            }
                        }
                    }
                }

                Item {
                    Layout.fillHeight: true
                }
            }

            // every app
            GridView {
                id: allGrid

                clip: true
                cellWidth: Math.floor(width / 6)
                cellHeight: 92
                boundsBehavior: Flickable.StopAtBounds
                model: menu.launcher ? menu.launcher.allAppsModel : null
                delegate: AppTile {
                    onTriggered: menu.trigger(allGrid)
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
                        onGlass: true
                        onTriggered: menu.trigger(resultsList)
                    }
                    onCountChanged: currentIndex = count > 0 ? 0 : -1
                    QQC2.ScrollBar.vertical: QQC2.ScrollBar {}

                    // GridView's names, so the search box can treat every view alike
                    function moveCurrentIndexLeft() {}
                    function moveCurrentIndexRight() {}
                }

                Text {
                    anchors.centerIn: parent
                    width: parent.width - 64
                    horizontalAlignment: Text.AlignHCenter
                    visible: resultsList.count === 0
                    text: i18n("Nothing found for \"%1\"", search.text)
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    color: "#c9dae6"
                    font.pixelSize: 13
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            height: 1
            color: Qt.rgba(1, 1, 1, 0.18)
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 12

            Avatar {
                implicitWidth: 40
                implicitHeight: 40
                round: true
                fullName: menu.launcher ? menu.launcher.user.fullName : ""
                loginName: menu.launcher ? menu.launcher.user.loginName : ""
            }

            Text {
                Layout.fillWidth: true
                text: menu.launcher ? (menu.launcher.user.fullName || menu.launcher.user.loginName) : ""
                textFormat: Text.PlainText
                elide: Text.ElideRight
                color: "#ffffff"
                font.pixelSize: 14
            }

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
