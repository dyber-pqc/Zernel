// Zernel Modern Centered layout: centered launcher and icon-only tasks,
// tray and clock at right.
//
// Not active yet. Plasma only reads contents/layouts/. The taskbar style
// switch that applies this file arrives in Phase 2.
// Written against the Plasma 6.3 desktop scripting API (Debian 13).

var panel = new Panel;
panel.location = "bottom";
panel.height = 56;
panel.lengthMode = "fill";
panel.floating = false;
panel.hiding = "none";
panel.opacity = "translucent";

panel.addWidget("org.kde.plasma.panelspacer");

// Kickoff stands in for "org.dyber.zernel.launcher" in centered mode
// until that plasmoid exists (Phase 2).
var launcher = panel.addWidget("org.kde.plasma.kickoff");
launcher.currentConfigGroup = ["General"];
launcher.writeConfig("icon", "zernel-launcher");

panel.addWidget("org.kde.plasma.icontasks");

panel.addWidget("org.kde.plasma.panelspacer");
panel.addWidget("org.dyber.zernel.gpu");
panel.addWidget("org.kde.plasma.systemtray");
panel.addWidget("org.kde.plasma.digitalclock");

var desktopsArray = desktopsForActivity(currentActivity());
for (var i = 0; i < desktopsArray.length; i++) {
    var desktop = desktopsArray[i];
    desktop.wallpaperPlugin = "org.kde.image";
    desktop.currentConfigGroup = ["Wallpaper", "org.kde.image", "General"];
    desktop.writeConfig("Image", "file:///usr/share/wallpapers/ZernelLattice/");
}
