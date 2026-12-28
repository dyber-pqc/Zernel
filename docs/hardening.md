# Hardening

What a Zernel image does to keep other machines out, and how to let in what
you need. All of it applies to the live session and to a system installed
from the image.

| | What it does | Where |
|---|---|---|
| Firewall | Drops connections from other machines, except SSH (port 22), ICMP, the DHCP client and replies to this machine's own connections | package `zernel-firewall`, service `zernel-firewall.service` |
| zerneld | Answers this machine only (127.0.0.1, ports 9091 and 9092). Other machines only with a token | `zerneld.service`, [configuration.md](configuration.md#zerneld-configuration) |
| Dashboard, `zernel data serve`, `zernel notebook start` | Answer this machine only. The dashboard and `zernel data serve` answer other machines when started with `--listen`, without a sign-in | `zernel-dashboard --listen`, `zernel data serve --listen` |
| Repository password | In `/etc/apt/auth.conf.d/zernel.conf`, readable by root only, and in no package | the image build and the disk installer |
| Security updates | Looked for every day and installed by themselves; the machine is never restarted by itself | package `zernel-auto-updates` |

`zernel secure scan` checks all of these on a running machine.

## Firewall

```bash
zernel secure firewall                                     # what is allowed, and whether it is on
sudo zernel secure firewall allow 8443                     # a port, from everywhere
sudo zernel secure firewall allow 8443 --from 10.0.0.0/24  # a port, from one network
sudo zernel secure firewall allow 4791/udp --from 10.0.0.0/24
sudo zernel secure firewall allow --from 10.0.0.0/24       # every port, from one network
sudo zernel secure firewall remove 8443 --from 10.0.0.0/24
```

The machines of one training run connect to each other on ports that
change from run to run (NCCL, `torch.distributed`), so allow their network
as a whole, as in the fifth line, rather than single ports. Use the network
the machines share, never one that reaches the internet.

The rules are in a table of their own, `inet zernel`, with one chain on the
input hook. `allow` writes one line to `/etc/zernel/firewall.d/zernel.rules`
and reloads the firewall; any other `*.rules` file in that folder is read
too, one nftables rule per line. A rule that nftables does not accept is
not kept. When a file in the folder does not load at boot, only the
built-in rules apply, and `journalctl -u zernel-firewall` says why.

Things to know:

- Ports that Docker publishes for containers (`docker run -p`) do not pass
  through this chain: Docker forwards them itself. Publish on 127.0.0.1
  (`-p 127.0.0.1:8080:80`) to keep a container to this machine.
- The nftables package's own `nftables.service` is not enabled. If you enable it, the
  `flush ruleset` at the top of `/etc/nftables.conf` also removes Zernel's
  table until `systemctl restart zernel-firewall`.
- On the desktop, KDE Connect (pairing with a phone) listens on ports 1714
  to 1764, which the firewall keeps closed. To use it on a network you
  trust: `sudo zernel secure firewall allow 1714-1764/tcp --from 192.168.1.0/24`
  and the same with `/udp`.
- Turn the firewall off with `sudo systemctl disable --now zernel-firewall`.

## Security updates

`zernel-auto-updates` sets apt to look for updates every day and to
install security updates with unattended-upgrades: the base system's (as
listed in `/etc/apt/apt.conf.d/50unattended-upgrades`) and Zernel's, from
the suite of Zernel's repository labelled `Zernel-Security`. Other updates,
Zernel's preview packages among them, wait for `sudo apt upgrade`. So
does the kernel: it comes from the backports suite, which unattended-upgrades
does not install from. Nothing
restarts the machine; after an update that needs it, `/run/reboot-required`
exists. What was installed is in `/var/log/unattended-upgrades/`.

Turn it off with `sudo apt-get remove zernel-auto-updates`.

## Repository password

Zernel's apt repository asks for a user name and password, which the image
has in `/etc/apt/auth.conf.d/zernel.conf` (mode 0600, root). It is not in
the `zernel-archive` package: a downloaded `.deb` stays in
`/var/cache/apt/archives`, which every user can read. Versions up to
0.1.0+20261228T015527Z carried it there; updating `zernel-archive` deletes
those old copies, and the login file stays as it is.
