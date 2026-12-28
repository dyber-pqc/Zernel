# Zernel look for the editor

A second, separate extension that changes how the editor itself looks. It
is kept apart from Zernel ML Studio so that installing ML Studio in an
editor of your own never rearranges it. It has no code: a colour theme and
default settings.

| Part | What it does |
|---|---|
| `themes/zernel-emerald-light.json` | Zernel Emerald, the theme for a light desktop and the one the apps doc gives ML Studio: deep green window chrome, pale green side panes, white content |
| `themes/zernel-obsidian-dark.json` | Zernel Obsidian, the theme for a dark desktop: near-black content, amber for what is active, a violet tint where something is chosen |
| `themes/zernel-lattice-light.json` | Zernel Lattice, the desktop's own colours: dark blue window chrome, pale blue side panes, white content |
| `configurationDefaults` in `package.json` | The arrangement: lists on the right, tool tabs on top of them, the menu in the title bar, the product name in the window title, B612 Mono for code |

All three themes are written by `build-theme.js` from the colours in
`design/tokens.json`, which also checks that every piece of text in them
reaches a contrast of 4.5 to 1. The editor follows the desktop: Emerald
when it is light, Obsidian when it is dark.

The editor draws its first window before it reads its extensions, so on a
first start these defaults would arrive a moment late. The choices that
are visible at once are therefore repeated in the settings a new user of
a Zernel machine starts with (`../skel/settings.json`). Keep the two in
step.

Every default can be changed in Settings. Nothing here copies the artwork,
icons, colours or names of another product.

```bash
node build-theme.js    # writes the themes, and fails if any text is too faint to read
```

The name and pictures of the editor (window, About box, title bar, empty
editor) are not set here, since an extension cannot change them: the
package `zernel-ml-studio` puts them in place (see `../debian`). The
buttons along the status bar belong to the ML Studio extension
(`../extension/src/toolbar.js`).
