# Runs on other machines

> Copyright (C) 2026 Dyber, Inc.

A training script can run on another machine and still be recorded here:
what it prints, its metrics and their history, its settings, what it uses
of that machine, and the files it writes there. The machine is reached
over SSH, with the system's own `ssh`.

```bash
zernel machine add gpu --host 10.0.0.5 --user ada
zernel machine host-key gpu
zernel machine trust gpu --fingerprint SHA256:...
zernel machine check gpu
zernel run --on gpu train.py --epochs 10
```

In ML Studio the same is the **Machines** list of the Zernel pane, and
**Run** asks where to run once there is a machine
(see [ml-studio.md](ml-studio.md#runs-on-other-machines)).

## What a machine is

A machine is a host of your SSH settings, `~/.ssh/config`, written with
one plain name: `Host gpu` is a machine, `Host *.lab` is not. Files named
by `Include` are read too. `zernel machine add` writes a new entry at the
end of the file and changes nothing else in it. Everything ssh reads for
the host still holds: its keys, the agent, a jump host (`ProxyJump`).

The machine needs Linux, an SSH server, `sh`, Python 3 with whatever the
script imports, GNU `tail` and `setsid` (coreutils and util-linux, there on
most Linux systems), and `/proc` for the looks at what a run uses. rsync
and `nvidia-smi` are used where they are there.

Logging in is ssh's: a key, the agent, or a password. A run started in a
terminal (which is where ML Studio starts one) can ask there for a
passphrase or a password. A check, and connecting again after a lost
connection, ask nothing: they work with the agent or a key without a
passphrase only.

## Host keys

Zernel connects only to a machine whose host key ssh knows, and refuses
one whose key has changed (`StrictHostKeyChecking=yes`). There is no switch
to turn this off.

A new machine's key is taken in two steps, as ssh does when it asks in a
terminal, but without logging in:

1. `zernel machine host-key gpu` asks the machine for its key and shows
   the fingerprint. No key and no password is offered to the machine: ssh
   takes the key into a file of its own and stops.
2. Check the fingerprint with whoever runs the machine, over another way
   than this connection. On the machine,
   `ssh-keygen -l -f /etc/ssh/ssh_host_ed25519_key.pub` shows it.
3. `zernel machine trust gpu --fingerprint SHA256:...` asks again and adds
   the key to `~/.ssh/known_hosts` only when the machine still offers the
   key with that fingerprint.

Once connected over the trusted key, ssh may add the machine's other host
keys (RSA, ECDSA) to `known_hosts` itself: the trusted key vouches for them
(`UpdateHostKeys`, on by default in OpenSSH).

`trust` refuses a machine ssh knows a key for already. When a key has
changed, Zernel says so and does not connect. If the change is expected
(the machine was set up again), remove the old key with
`ssh-keygen -R <host>` and trust the new one. A run that started with one
key is not followed over a connection that shows another.

Checking the fingerprint is what makes the first connection safe: nothing
in Zernel can tell a real key from one shown by someone in between.

## The key exchange

Each machine, and each run on one, shows the key exchange its connection
was made with, as ssh reported it (`ssh -v`):

| ssh's name | Shown as |
|---|---|
| `mlkem768x25519-sha256` | ML-KEM-768 with X25519, post-quantum |
| `sntrup761x25519-sha512` | Streamlined NTRU Prime with X25519, post-quantum (not a NIST standard) |
| anything else | its name, not post-quantum |

ML-KEM is the key exchange of FIPS 203, here together with X25519. OpenSSH
has it from 9.9 and prefers it from 10.0, which is the ssh of Zernel. A
machine with an older OpenSSH still works and is shown as not
post-quantum. Zernel does not change which exchange ssh picks: it reports
the one ssh used.

What this covers: the keys that encrypt the connection, so that traffic
recorded today cannot be read later with a quantum computer. What it does
not cover: the host key and your own key are classical signatures
(Ed25519, ECDSA or RSA). OpenSSH has no post-quantum signatures, and
nothing here claims any.

## A run

`zernel run --on gpu train.py --epochs 10` (the options of zernel come
before the script, what follows it is the script's):

1. Logs in once. Every step of the run goes through that one connection.
   Forwarding of the agent, of ports and of X11 is off for it, whatever
   `~/.ssh/config` says.
2. Looks at the machine: its Python, rsync, the GPUs `nvidia-smi` lists.
3. Copies this folder to `~/zernel-runs/<folder>-<8 letters>` there. The
   letters come from where the folder is here, so the next run from the
   same folder goes to the same place. With rsync on both sides only what
   changed is sent; without it, the whole folder goes as a tar stream.
   Left out: `.git` and other version control folders, `.venv`, `venv`,
   `node_modules`, Python's caches, and whatever a `.zernelignore` in the
   folder names (one pattern a line, as rsync and tar read them). Nothing
   there is removed.
4. Makes the record here, as for a run here, in
   `~/.zernel/experiments/<id>/`.
5. Starts the script there with the Python set for the machine:
   `python3`, unless `zernel machine set gpu --python <command or path>`
   or `--python` said otherwise. It runs in a session of its own, so that
   it goes on when the connection is gone, and its output goes to files
   beside the copy of the folder.
6. Follows it: what it prints is shown and kept, metrics are read from it
   as for a run here, and every few seconds the processes of the run are
   looked at over the same connection (memory, processor, and the GPUs
   where `nvidia-smi` is there).
7. At the end: the exit code, the time it took as the machine measured
   it, and the list of the files it wrote there.

Every argument reaches the script as it was typed. The commands for the
machine are given to `sh -s` on its standard input, with every word that
came from someone quoted, so no shell there reads them otherwise.

## When the connection is lost

The run goes on on the machine. zernel tries to connect again every 10
seconds for 10 minutes, then lets go and exits with code 75. The run is
then listed as **Not followed**. `zernel run --attach <id>`, or **Follow
It Again** on the page of the run, follows it from where the last follower
stopped: what it printed meanwhile comes first, and then the rest as it
comes. When it has ended meanwhile, its end is read and the record
finished.

Two things are not kept for the time nobody followed: metrics printed then
are dated when they are read, not when they were printed, and there are
no looks at what the run used.

When zernel itself is killed, the same holds, and its connection closes by
itself a minute later.

## Stopping

Ctrl+C, or SIGTERM to zernel, sends SIGTERM to the run's process group on
the machine, waits 10 seconds, and ends it with SIGKILL when it is still
there. The run is recorded as Interrupted and zernel exits with code 130.
A second Ctrl+C while it waits lets go at once.

## The files a run wrote

When a run ends, the files written in the copy of the folder while it ran
are listed, within the same bounds as for a run here (hidden folders,
caches and virtual environments are not looked through). They stay on the
machine. `zernel exp fetch <id> <path>`, or **Fetch** on the page of the
run, brings one to the same place in the folder here, where a checkpoint
can then be saved as a model. Only paths inside the folder are fetched.

Nothing on the machine is ever removed by zernel: the copies under
`~/zernel-runs` there stay until you remove them.

## Files

| Where | What |
|---|---|
| `~/.ssh/config` | The machines |
| `~/.ssh/known_hosts` | Their host keys |
| `~/.zernel/machines/<name>.json` | The Python set for a machine, and what its last check found |
| `~/.zernel/experiments/<id>/remote.json` | Which machine a run ran on, its folder and process there, the key exchange |
| `~/.zernel/experiments/<id>/remote.taken` | How much of its output is here, kept with every line |
| `~/zernel-runs/<folder>-<8 letters>/` on the machine | The copy of the folder |
| `.zernel-remote/<id>/` in that copy | The run's output there, and its exit code once it has ended |

## What was tried

Debian 13 machines in containers: one with the ML-KEM exchange and one
limited to a classical exchange without rsync; adding machines; unknown,
wrong and changed host keys; runs that end, fail, are stopped from a
terminal and from another program; a follower that was killed and one
whose connection was lost; fetching; arguments with quotes and shell
syntax in them. GPU figures were tried against a stand-in for
`nvidia-smi` only.

Not tried: a machine with a real NVIDIA GPU, a jump host, machines other
than Debian, a key with a passphrase held by an agent.

## What it does not do

- One run runs on one machine. Training across several machines at once
  (`torchrun` over nodes) is not part of this.
- There is no queue: a run starts at once.
- The editor works on the files here. It does not open folders on the
  machine.
- Only Linux machines.
- The older `zernel cluster` and the SSH part of `zernel job submit` are
  separate commands. They do not check host keys
  ([ml-audit.md](ml-audit.md), section 4.5), and `zernel run --on` does
  not use them.
