# Zernel's programs as packages

The programs of the Rust workspace, packaged so that apt can install and
update them: `zernel-cli` (the `zernel` command), `zerneld`,
`zernel-scheduler`, `zernel-pqcd`, `zernel-dashboard` and
`zernel-readiness-center`. They go to `/usr/bin`.

Nothing is compiled by these packages. The image build compiles the
workspace once (`distro/iso/build-iso.sh`, step 4), copies this directory
to a scratch place, puts the programs into `bin/` and their service,
D-Bus, polkit and launcher files into `system/` beside `debian/`, and
builds the packages from that (`distro/scripts/build-deb.sh`).
`LICENSE-ENTERPRISE` is copied in from the top of the repository.

| Package | Program | With it |
|---|---|---|
| zernel-cli | `zernel` | |
| zerneld | `zerneld` (crate zernel-ebpf) | its service, started at boot |
| zernel-scheduler | `zernel-scheduler` | its service, started at boot |
| zernel-pqcd | `zernel-pqcd` | its service, its D-Bus name and the polkit actions; started over D-Bus when asked |
| zernel-dashboard | `zernel-dashboard` | its service, not enabled |
| zernel-readiness-center | `zernel-readiness-center` | its launcher; desktop images only |
