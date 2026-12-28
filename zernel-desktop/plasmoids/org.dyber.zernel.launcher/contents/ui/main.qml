/*
 * Zernel Launcher: Plasma 6 widget
 * Copyright (C) 2026 Dyber, Inc.
 *
 * The orb on the taskbar and the menu it opens. Two styles share the same
 * data: Classic (two columns: pinned apps and places) and Modern (a
 * centered grid). Apps, search results and power actions come from
 * Plasma's own launcher models, so the menu always shows what is really
 * installed.
 */

import QtCore
import QtQuick
import QtQuick.Layouts

import org.kde.coreaddons as KCoreAddons
import org.kde.kirigami as Kirigami
import org.kde.plasma.core as PlasmaCore
import org.kde.plasma.plasma5support as P5Support
import org.kde.plasma.plasmoid
import org.kde.plasma.private.kicker as Kicker

PlasmoidItem {
    id: root

    readonly property bool modern: Plasmoid.configuration.mode === "modern"

    // Shared with the menus
    readonly property alias favoritesModel: rootModel.favoritesModel
    readonly property alias runnerModel: runnerModel
    readonly property alias recentModel: recentModel
    readonly property alias user: user
    readonly property var allAppsModel: rootModel.count > 0 ? rootModel.modelForRow(0) : null
    readonly property var resultsModel: runnerModel.count > 0 ? runnerModel.modelForRow(0) : null

    // Places a person goes to, as real folders. Folders that do not exist
    // on this system are left out.
    readonly property var places: {
        const list = [];
        const add = (label, icon, location) => {
            const found = StandardPaths.standardLocations(location);
            if (found.length > 0) {
                list.push({ label: label, icon: icon, url: "file://" + found[0], command: "" });
            }
        };
        add(i18n("Documents"), "folder-documents", StandardPaths.DocumentsLocation);
        add(i18n("Downloads"), "folder-download", StandardPaths.DownloadLocation);
        add(i18n("Pictures"), "folder-pictures", StandardPaths.PicturesLocation);
        list.push({ separator: true });
        add(i18n("Files"), "user-home", StandardPaths.HomeLocation);
        list.push({ label: i18n("Network"), icon: "folder-network", url: "remote:/", command: "" });
        list.push({ label: i18n("Control Center"), icon: "preferences-system", url: "", command: "systemsettings" });
        return list;
    }

    function close() {
        root.expanded = false;
    }

    function open(place) {
        if (place.command) {
            runner.run(place.command);
        } else {
            Qt.openUrlExternally(place.url);
        }
        close();
    }

    // id: "lock-screen", "logout", "reboot", "shutdown", "suspend" ...
    function system(id) {
        const row = systemRows[id];
        if (row !== undefined) {
            systemModel.trigger(row, "", null);
        }
        close();
    }
    property var systemRows: ({})

    function setTaskbarStyle(style) {
        runner.run("setsid -f zernel-taskbar-style " + style);
    }

    Plasmoid.icon: "zernel-launcher"
    // Let the orb use the full thickness of the taskbar.
    Plasmoid.constraintHints: Plasmoid.CanFillArea

    toolTipMainText: i18n("Zernel")
    toolTipSubText: i18n("Apps, places, search and power")

    preferredRepresentation: compactRepresentation
    switchWidth: -1
    switchHeight: -1

    Plasmoid.contextualActions: [
        PlasmaCore.Action {
            text: root.modern ? i18n("Use Classic Glass Taskbar") : i18n("Use Modern Centered Taskbar")
            icon.name: "view-list-icons"
            onTriggered: root.setTaskbarStyle(root.modern ? "classic" : "modern")
        }
    ]

    Kicker.RootModel {
        id: rootModel

        autoPopulate: false
        appletInterface: root
        flat: true
        sorted: true
        showSeparators: false
        showTopLevelItems: true
        showAllApps: true
        showAllAppsCategorized: false
        showRecentApps: false
        showRecentDocs: false
        showPowerSession: false
        showFavoritesPlaceholder: false

        Component.onCompleted: {
            favoritesModel.initForClient("org.dyber.zernel.launcher.favorites.instance-" + Plasmoid.id);
            if (!Plasmoid.configuration.favoritesPortedToKAstats) {
                if (favoritesModel.count < 1) {
                    favoritesModel.portOldFavorites(Plasmoid.configuration.favorites);
                }
                Plasmoid.configuration.favoritesPortedToKAstats = true;
            }
            refresh();
        }
    }

    Kicker.RunnerModel {
        id: runnerModel

        appletInterface: root
        mergeResults: true
        favoritesModel: rootModel.favoritesModel
    }

    Kicker.RecentUsageModel {
        id: recentModel

        favoritesModel: rootModel.favoritesModel
    }

    Kicker.SystemModel {
        id: systemModel
    }

    // Remember which row of the system model is which action.
    Instantiator {
        model: systemModel
        delegate: QtObject {
            required property int index
            required property var model
        }
        onObjectAdded: (index, object) => {
            const rows = root.systemRows;
            rows[object.model.favoriteId] = index;
            root.systemRows = rows;
        }
    }

    KCoreAddons.KUser {
        id: user
    }

    P5Support.DataSource {
        id: runner

        engine: "executable"
        connectedSources: []

        function run(command) {
            connectSource(command);
        }

        onNewData: (source, data) => disconnectSource(source)
    }

    compactRepresentation: MouseArea {
        id: orb

        readonly property bool vertical: Plasmoid.formFactor === PlasmaCore.Types.Vertical
        readonly property int size: vertical ? width : height

        Layout.minimumWidth: vertical ? -1 : size
        Layout.maximumWidth: vertical ? -1 : size
        Layout.minimumHeight: vertical ? size : -1
        Layout.maximumHeight: vertical ? size : -1

        activeFocusOnTab: true
        hoverEnabled: true

        Accessible.role: Accessible.Button
        Accessible.name: i18n("Zernel Launcher")
        Accessible.description: root.toolTipSubText
        Accessible.onPressAction: root.expanded = !root.expanded

        onClicked: root.expanded = !root.expanded
        Keys.onPressed: event => {
            if (event.key === Qt.Key_Space || event.key === Qt.Key_Return || event.key === Qt.Key_Enter) {
                root.expanded = !root.expanded;
                event.accepted = true;
            }
        }

        Kirigami.Icon {
            anchors.centerIn: parent
            width: orb.size
            height: orb.size
            source: "zernel-launcher"
            active: orb.containsMouse || root.expanded
            scale: orb.pressed ? 0.94 : 1

            Behavior on scale {
                NumberAnimation { duration: Kirigami.Units.shortDuration }
            }
        }

        // Keyboard focus ring, in the accent colour
        Rectangle {
            anchors.centerIn: parent
            width: orb.size - 2
            height: width
            radius: width / 2
            color: "transparent"
            border.width: 2
            border.color: "#33c9ff"
            visible: orb.activeFocus
        }
    }

    fullRepresentation: FocusScope {
        id: menu

        // The mockups' sizes, less the popup's own 6 px margins.
        Layout.minimumWidth: root.modern ? 648 : 468
        Layout.maximumWidth: Layout.minimumWidth
        Layout.preferredWidth: Layout.minimumWidth
        Layout.minimumHeight: root.modern ? 768 : 588
        Layout.maximumHeight: Layout.minimumHeight
        Layout.preferredHeight: Layout.minimumHeight

        focus: true

        Loader {
            id: loader

            anchors.fill: parent
            focus: true
            source: root.modern ? "ModernMenu.qml" : "ClassicMenu.qml"
            onLoaded: item.launcher = root
        }

        Connections {
            target: root

            function onExpandedChanged() {
                if (root.expanded && loader.item) {
                    loader.item.reset();
                }
            }
        }
    }
}
