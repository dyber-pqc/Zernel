// Zernel Classic Glass layout: bottom panel, launcher at left, quick launch
// and labeled window buttons, tray and clock at right.
// Written against the Plasma 6.3 desktop scripting API (Debian 13).

var panel = new Panel;
panel.location = "bottom";
panel.height = 48;
panel.lengthMode = "fill";
panel.floating = false;
panel.hiding = "none";
// Translucent, so the blurred wallpaper shows through as glass.
panel.opacity = "translucent";

// Kicker stands in for "org.dyber.zernel.launcher" until that plasmoid
// exists (Phase 2). The lattice orb is already its button.
var launcher = panel.addWidget("org.kde.plasma.kicker");
launcher.currentConfigGroup = ["General"];
launcher.writeConfig("icon", "zernel-launcher");

// Pinned apps show as icons (quick launch), running windows get labels.
var tasks = panel.addWidget("org.kde.plasma.taskmanager");
tasks.currentConfigGroup = ["General"];
tasks.writeConfig("launchers", [
    "applications:org.kde.dolphin.desktop",
    "applications:firefox-esr.desktop",
    "applications:org.kde.konsole.desktop"
]);

panel.addWidget("org.kde.plasma.marginsseparator");
panel.addWidget("org.dyber.zernel.gpu");
panel.addWidget("org.kde.plasma.systemtray");
panel.addWidget("org.kde.plasma.digitalclock");

// Desktop: lattice wallpaper. The sidebar gadgets are added here once the
// org.dyber.zernel.gadget.* plasmoids exist (Phase 4).
var desktopsArray = desktopsForActivity(currentActivity());
for (var i = 0; i < desktopsArray.length; i++) {
    var desktop = desktopsArray[i];
    desktop.wallpaperPlugin = "org.kde.image";
    desktop.currentConfigGroup = ["Wallpaper", "org.kde.image", "General"];
    desktop.writeConfig("Image", "file:///usr/share/wallpapers/ZernelLattice/");
}
