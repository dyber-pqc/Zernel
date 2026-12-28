# Zernel's programs as packages

The programs of the Rust workspace, packaged so that apt can install and
update them: `zernel-cli` (the `zernel` command), `zerneld`,
`zernel-scheduler`, `zernel-pqcd`, `zernel-dashboard` and
`zernel-readiness-center`, which go to `/usr/bin`, and `zernel-scx-layered`,
the one program here that is not Dyber's.

Nothing is compiled by these packages. The image build compiles the
workspace once (`distro/iso/build-iso.sh`, step 4), copies this directory
to a scratch place, puts the programs into `bin/` and their service,
D-Bus, polkit and launcher files into `system/` beside `debian/`, and
builds the packages from that (`distro/scripts/build-deb.sh`).
`LICENSE-ENTERPRISE` is copied in from the top of the repository.

| Package | Program | With it |
|---|---|---|
| zernel-cli | `zernel` | |
| zerneld | `zerneld` (crate zernel-ebpf) | its service, started at boot, answering this machine only (127.0.0.1); other machines need a token (`docs/configuration.md`) |
| zernel-scheduler | `zernel-scheduler` | its service and Zernel's layers (`/usr/share/zernel/scheduler/layers.json`); not enabled, `zernel sched on` switches it on |
| zernel-scx-layered | `scx_layered`, from the sched-ext project (GPL-2.0), in `/usr/libexec/zernel` | the licences of the crates in it; built by `distro/scripts/build-scx.sh`, whose source archive goes beside the ISO |
| zernel-pqcd | `zernel-pqcd` | its service, its D-Bus name and the polkit actions; started over D-Bus when asked |
| zernel-dashboard | `zernel-dashboard` | its service, not enabled; it answers this machine only and has no sign-in |
| zernel-firewall | `zernel-firewall`, a shell script, in `/usr/lib/zernel-firewall` | its service, started at boot: nftables, inbound only SSH and what `zernel secure firewall allow` lets in (`docs/hardening.md`) |
| zernel-auto-updates | none | apt settings: look for updates every day and install security updates with unattended-upgrades |
| zernel-readiness-center | `zernel-readiness-center` | its launcher; desktop images only |
