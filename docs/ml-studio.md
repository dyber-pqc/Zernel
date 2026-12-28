# Zernel ML Studio

> Copyright (C) 2026 Dyber, Inc.

Zernel ML Studio is the code editor of the Zernel desktop image, made for
people who train and serve models. It is the VSCodium editor with two
Zernel extensions, plus Python and notebook support, all installed for
every user. Find it in the launcher as **Zernel ML Studio**.

## What it adds to the editor

Everything is in the **Zernel ML Studio** pane.

| List | What it shows | Where it comes from |
|---|---|---|
| Runs | The runs `zernel run` recorded, each with its state in words | `zernel exp list --json` |
| Datasets | The `.csv`, `.tsv`, `.jsonl`, `.ndjson` and `.parquet` files of the open folder | The folder |
| GPU memory | Memory in use on each GPU, or why there are no figures | `zerneld` |
| Models | Checkpoints kept with `zernel model save`, each with what is known of its signature | `zernel model list --json` |
| Model servers | Servers that answer on this machine or were added, and their models | The servers |
| Machines | The machines of your SSH settings to run on, with what the last check found | `zernel machine list --json` |

The ML tools page, below, is not a list of the pane but a page of its own.

**Run File as Experiment** starts the open Python file with `zernel run`
in the terminal and opens the page of the run beside the code. The page
draws every metric over the run while it is going, lists the last values
and the settings the script was started with, and opens the log. For a run
that failed it shows the end of the log, where the reason usually is.
Ctrl+C in the terminal stops a run, which is then listed as Interrupted
with everything it recorded.

**Compare with Another Run** draws two runs in the same charts and lists
what each measured last and which settings differ. It does not say which
run is better: whether lower or higher is good depends on the metric.

**The runs table** (the table button above the Runs list, or Open the
Runs Table in the Command Palette) sets up to 500 of the newest runs side
by side in one tab. There is a column for every result and every setting
any run has, and for what a run used of the machine. At first it shows
the three results and three settings that the most runs have. Columns
chooses others, and the choice is kept. A click on a heading orders the
table by that column: a run with no value there comes last either way.
The filter looks in names, ids, states, tags, notes and settings, and the
tag choice narrows to one tag. Two ticked runs can be compared. The table
orders and filters. It does not mark a best run.

**The page of a run** also has, below its charts and tables:

- **Tags and note.** A tag is a short word to find runs by, a note is
  what you tried and what you made of it. Both are yours, kept by
  `zernel exp tag` and `zernel exp note` apart from what zernel observed.
  They are changed on the page, from the row of the run in the list, and
  from the Command Palette, and shown in the list and the table.
- **What it used of the machine.** Memory at most, and processor use in
  percent of one core, with a chart of each over the run. Where
  `nvidia-smi` is there, how busy the GPUs were and the GPU memory the
  run held. The figures are from looks zernel takes every few seconds at
  the processes of the run ([cli.md](cli.md#zernel-run-script-args)),
  and the page says how many looks, and that what happened between two is
  not in them. A machine without an NVIDIA GPU is said to have shown
  none. No figure is made up. The charts are drawn from zero, so that a
  small change does not look like a large one.
- **Files it wrote.** The files written in the folder of the run while it
  was going, each with its size and time. One whose name ends as model
  weights do has **Save as a Model**, which keeps it with this run as its
  origin and signs it ([Models you can vouch for](#models-you-can-vouch-for)).
  The list is a look at the folder and says so: a file another program
  wrote there in that time is in it too.

The GPU part was tried with a stand-in for `nvidia-smi`, and not on a
machine with a GPU.

**Summarise Dataset** reads a data file from start to end and shows what
each column holds, how many rows lack a value, rows that are exact copies,
and how often each value of a column appears (the balance of the
classes). The reading is done by `zernel data profile`. A `.parquet` file
opens in the same page when it is opened from the file list: the editor
can show nothing of it otherwise, as it is not text.

Under the summary, **Rows** is a grid of the rows as they are in the file,
100 at a time, with First, Previous, Next, Last and Go to row. Its first
page is read at once, so it is there before the summary of a large file
is done. A value the row does not have is shown as a dot. The grid does
not order or filter the rows: that needs the whole file read. The pages
are read by `zernel data rows` ([cli.md](cli.md#zernel-data-rows-file)):
a page far down a large CSV file takes as long as reading the file up to
it, and a page of a Parquet file is read from the group of rows it is in.

**Talk to a Model** opens a conversation with a model that a server
offers. It sends your instructions as the system message, lets you set the
temperature and the longest reply, shows the reply as it is written, and
reports its length and speed when the server reports them. A conversation
can be continued with another model to compare them.

Notebooks (`.ipynb`) open in the editor. Their kernel is the one of the
system (`python3-ipykernel`), which the Zernel ML environment can see.

## Setting up without a terminal

**ML Tools** (in the Command Palette, in the guide, and behind the tools
button above the Runs list) opens a page of the tools `zernel install`
knows, in groups, each with its state in words and one button: Install or
Remove. The button starts `zernel install` in a tab of the terminal
panel, where what it prints can be read, and the page shows the tool as
being worked on until it ends. One tool is worked on at a time. A tool
that is of use only with an NVIDIA GPU asks before it is installed on a
machine without one. The page decides nothing itself: what there is and
in which state is what `zernel install --list --json` says.

**Install Ollama on this machine**, where no model server answers, does
the same for the model server. Under the Ollama of this machine, on the
page and in the Model servers list, **Fetch a model** asks for a name,
has Ollama fetch it and shows how far it is, with a way to stop. A model
can be removed again. This speaks Ollama's own API, and only to an Ollama
on this machine: a server somewhere else is its owner's to fill.

**New ML Project** asks for a name, runs `zernel init` in
`~/zernel-projects` or a folder you choose, and opens the new folder with
its training script. The editor opens a folder it has not seen before in
Restricted Mode, and by itself shows no more than a thin bar at the top.
The answer is the user's to give and an extension cannot give it, so ML
Studio asks for it in the window of a project it has just made, with the
editor's own question and the reason in plain words: one click. That
question is an API of the editor that is still a proposal
(`workspaceTrust`), which the editor allows to extensions that come with
it. Where it is not allowed, a notice leads to the editor's trust page
instead. Once the folder is trusted, ML Studio brings the script to the
front and asks for the arguments to run it with, the same question as
Run File as Experiment. The question stays until it is answered or
dismissed: a notice in its place was gone after a few seconds, and was
missed on the booted image.

The charts of a run are drawn against steps where the script counts
steps, against epochs where it counts those, and against time otherwise.

## Models you can vouch for

**Save a Model** (the plus above the Models list, the Command Palette, or
a right click on a checkpoint file or folder in the file list) asks for
the checkpoint, a name and a tag, and runs `zernel model save`. That
command finds the run that wrote the checkpoint and, where you have a
key, signs the model with ML-DSA: every file of it, together with the
account of where it came from ([cli.md](cli.md#zernel-model-save-path)).
Saving over a name and tag that are taken asks first.

Each row of the Models list says what is known of the signature of its
model: not signed, signed by which key and not checked yet, or, once it
was checked in this window, verified or changed. A list checks nothing,
and a row never says "verified" for a signature that was only found.

A click on a row opens **the page of the model**, which has
`zernel model verify` check the signature at once: every file is read.
The page shows the finding in words, with a mark, and under it:

- who signed, with which algorithm and key, when the signer says it was
  signed, and how many files the signature covers
- where the model came from: the run, how it was tied to the model, the
  script and its SHA-256, the commit, the settings and the results. From
  a valid signature this is headed "as the signer states it". Without
  one it is the note zernel made when the model was saved, and is headed
  and described as not signed
- for a model that changed since it was signed, each file that was
  changed, added or removed
- what a signature shows and what it does not

**Open the Run** leads to the page of that run where it is in the
records of this machine. **Sign**, on the page of a model without a
signature and beside its row, runs `zernel model sign`. With no key yet
it asks first, saying what is about to be made: a signing key named
`default`, a file in `~/.zernel/pqc` that only you can read, without a
passphrase and without another copy. Signing a model that is signed
already, and signing one whose files changed since it was saved, are not
offered: the first is `zernel model sign --replace` in a terminal, the
second is refused by zernel.

The key is held in a file, not in a TPM or another device, and the
signature is made by OpenSSL on the processor. The mockup of ML Studio
shows checkpoints signed by a QUAC 100 with a key in QuantaTPM, and
encrypted. None of that is here.

Tried on the live image with a model saved from the PyTorch starter. A
model of many gigabytes was not tried: checking and signing read all of
it, and how long that takes on such a model was not measured.

## Python and the Zernel ML environment

No ML tools come with the image. `zernel install pytorch` and the like
put them into one Python environment of the user, `~/.zernel/ml-env`
([cli.md](cli.md#ml-tools-zernel-install)), and `zernel run` starts
scripts with it.

ML Studio uses the same environment. As soon as it exists, also when it
is created while the editor is open, ML Studio makes it the Python
interpreter of the open folder, so that Run, Debug and the terminal of
the editor use it. It does this once for each folder: a different
interpreter chosen afterwards stays chosen. Before the environment
exists, the interpreter is the Python of the system.

The editor opens a folder it has not seen before in Restricted Mode,
with Python support switched off, until the folder is trusted (Manage,
in the bar at the top, then Trust). ML Studio waits for that, and for
the Python extension to come back, before it chooses the interpreter.

A notebook asks for its kernel the first time it is run. The environment
is in that list as `ml-env`, under Python Environments.

## Model servers

ML Studio speaks the chat API that Ollama, vLLM, llama.cpp and LM Studio
share. It looks for them on this machine at their usual ports:

| Server | Address looked at |
|---|---|
| Ollama | `http://127.0.0.1:11434/v1` |
| vLLM | `http://127.0.0.1:8000/v1` |
| A server on port 8080, such as llama.cpp or `zernel model deploy` | `http://127.0.0.1:8080/v1` |
| LM Studio | `http://127.0.0.1:1234/v1` |

None of these comes with the image. `zernel install ollama` adds Ollama
for the user who runs it, as a service that listens on this machine only
([cli.md](cli.md#ollama)), and `ollama pull <model>` fetches a model for
it. The server and its models then appear under Model servers without
anything being set up in the editor.

The chat was tried on the live image with a model fetched this way (a
small one, on the processor of a virtual machine), and before that only
against a test server. No other server of the table has been tried.

**Add a Model Server** adds a server somewhere else by its address. Every
conversation says at the top where its messages go, and marks it when they
leave the machine or travel unencrypted. A key, when a server needs one,
is kept with the secrets of the editor under the address it belongs to. It
is sent only there, and is not written to the settings.

Conversations are kept in their tab. Closing the tab ends them.

## Asking a model about your runs

A conversation can let the model look at what zernel recorded: the runs,
how each metric went, their logs, the saved models and the data files of
the open folder. The model asks `zernel mcp`, zernel's tool server, whose
tools only read ([cli.md](cli.md#zernel-mcp)). Ask it why a run diverged,
which run did best and with what settings, or whether the labels of a
data file are balanced.

- **Let the model look at your runs, saved models and data files**, at
  the top of a conversation, is on for a server on this machine and off
  for one somewhere else. For a server somewhere else, what the tools
  give (settings, results, lines of logs, rows of data) is sent there
  with the messages, and the page says so beside the switch. Changing to
  a model somewhere else turns it off.
- Everything the model looked up is listed above its reply, each with
  what it was given. Open a line to read it and check the reply against
  it.
- **Ask a Model About This Run**, on a run in the Runs list and on the
  page of a run, opens a conversation with a model of a server that
  answers (those on this machine first) and writes a question about that
  run in the box. It is sent when you send it.
- Data files are read in the open folders only. With no folder open,
  none is read.
- A model needs to take tools. Most recent ones served by Ollama, vLLM
  and llama.cpp do, when the server is set up for it. One that does not
  answers without looking anything up, and its reply says so.
- What the model makes of what it was given is its own: check its reply
  against the lines above it. Tried with Qwen 2.5 served by Ollama on a
  processor, without a GPU. The 7B model looked up what it needed and
  answered from it: why a run diverged, which run had the lowest loss and
  with what learning rate, whether labels were balanced, which settings
  differed. The 1.5B model often made up run ids, wrote a tool call as
  text instead of making it, or read balanced labels into 77.5% of one
  class. One request took the 7B model about 10 to 70 seconds there.
- A model asks a tool at most 8 times in one reply and goes 6 rounds at
  most, then has to answer with what it has.

## Runs on other machines

The **Machines** list holds the hosts of your SSH settings
(`~/.ssh/config`). **Add a Machine** (the + above the list) asks for a
name, the host, the user and the port, adds them there, and checks the
machine. Each machine shows where it is, whether its connection was made
with a post-quantum key exchange (ML-KEM-768 with X25519, from OpenSSH
9.9 on), and how many GPUs it has. The tooltip has the rest: the host key,
the system, the Python runs start with, and whether rsync is there.

A machine whose host key ssh does not know yet is not connected to. A
click on it asks the machine for its key and shows the fingerprint, to be
checked with whoever runs the machine. **Trust This Key** adds it only
when the machine still offers that key. A machine whose key has changed is
refused, with what to do.

Once there is a machine, **Run** asks where to run: this computer or one
of the machines. On a machine, the folder is copied there and the script
runs there; the run is recorded here and its page is the same as for a
run here, with the machine and its key exchange at the top. The files it
wrote stay on the machine, and **Fetch** brings one to the same place in
the folder here, where a checkpoint can be saved as a model. When the
connection is lost the run goes on there; its page then says **Not
followed**, and **Follow It Again** picks it up where it was. **Open a
Terminal on This Machine** opens ssh to it in the editor's terminal, and
**Set the Python for This Machine** sets the Python runs there start with.

How all of this works, and what it does not do, is in
[remote-machines.md](remote-machines.md).

## What it does not do

- It is not an AI coding assistant. Its conversations can look at runs,
  models and data files through zernel's tools, which only read, but
  they do not read or write your code. **Add an AI Assistant** offers to
  install one (Continue) from the extension registry. That one is a
  separate project and needs a model you point it at. Whether it can use
  `zernel mcp` was not tried.
- The grid of rows does not order or filter them, and does not show
  more than 100 rows at a time.
- Parquet files are read, not written: `zernel data split` and `shard`
  take the other formats only.
- What a run used of the machine is seen in looks every few seconds, not
  measured without gaps, and only for the processes of the run. Power,
  temperature, disk and network are not looked at.
- A model is signed with a key kept in a file. Keys in a TPM or on a
  QUAC 100, and encrypted checkpoints, are not supported.
- The signature of a model that somebody else signed can be checked once
  their public key is in your key store (`zernel pqc import`, in a
  terminal). ML Studio has no page for keys yet.
- Timings of CUDA calls and of data loading are not shown: nothing in
  Zernel measures them (see [ml-audit.md](ml-audit.md)).
- The editor is VSCodium under the name Zernel ML Studio. Its window, the
  start of its title bar, its About box and an empty editor show the
  Zernel name and pictures, but its folder of settings
  (`~/.config/VSCodium`) and its command (`codium`) keep VSCodium's names.
- There is no toolbar under the menu: the editor has no place for one. The
  buttons are along the status bar instead (see [Look](#look)).
- It does not open folders on another machine: a run on a machine is
  started from the files here. One run runs on one machine; training
  across several at once is not part of it.

## How it is put together

| Part | Where | Licence |
|---|---|---|
| Zernel ML Studio extension | `zernel-desktop/apps/ml-studio/extension` | Zernel Enterprise |
| Zernel look for the editor (colours, arrangement) | `zernel-desktop/apps/ml-studio/look` | Zernel Enterprise |
| Packaging of the two, the launcher | `zernel-desktop/apps/ml-studio/debian` | Zernel Enterprise |
| VSCodium | Fetched by `distro/scripts/fetch-editor.sh` | MIT |
| Python, Python Debugger, Jupyter, Jupyter Notebook Renderers | Fetched by the same script from the Open VSX registry | MIT |

The extension keeps no data and decides nothing about runs or datasets.
`zernel` records and reads them and answers in JSON
([cli.md](cli.md#json-output)), and the extension shows the answers. It is
plain JavaScript with no build step and nothing to download at run time.
Its tests run with `npm test` in its folder.

On the image the pieces are three packages:

| Package | Holds |
|---|---|
| `codium` | VSCodium, as its project publishes it |
| `zernel-ml-studio` | The two Zernel extensions, the launcher, the name and pictures of the editor, the settings a new user starts with, the helper that builds the editor's font cache, and the package source of VSCodium |
| `zernel-editor-addons` | The Python and Jupyter extensions, unpacked and not changed, with their licence files |

`zernel-ml-studio` puts its launcher in the place of VSCodium's with
`dpkg-divert`, so there is one entry in the launcher and the desktop still
matches the windows of the editor to it. It does the same with the
pictures VSCodium shows in its window and About box (`code.png`), in an
empty editor (the four `letterpress` pictures, kept in two places) and at
the start of its title bar (`code-icon.svg`, also in two places): ten
files, all drawn by `zernel-desktop/brand/build_marks.py`. The name is in
the editor's `product.json`, which belongs to `codium`; the helper
`/usr/lib/zernel-ml-studio/name-editor` writes "Zernel ML Studio" into it
when the package is installed and again, through a dpkg trigger, every
time `codium` is updated. Removing the package gives VSCodium its
launcher, its pictures and its name back.

### The first start

Three things would spoil the first start of the editor, and each is dealt
with where it arises.

**Fonts.** The editor carries its own copy of the font library, whose
cache has another format than the system's. With no cache in its format
it reads every font on the machine before it shows a window: more than a
minute and a half on the live image, which has about 800 MB of fonts.
`zernel-ml-studio` builds that cache for all users when it is installed,
and again whenever fonts or the editor change (a dpkg trigger that runs
`/usr/lib/zernel-ml-studio/warm-font-cache`). The ISO build reports the
cache formats it finds and warns when the editor's is missing.

A font cache is good only while its folder of fonts has the time the
cache remembers. Packing a live image sets every file time later than the
start of the build back to that start, so a cache built in between would
be thrown away on the first start. The build announces that moment in
`SOURCE_DATE_EPOCH`, and the helper passes it on to the editor's font
library, which then remembers that time instead of the real one.

**The look.** The editor draws its first window before it has read its
extensions, so defaults that an extension brings arrive a moment late. The
choices that are visible at once (colours, arrangement, the title, no
welcome page of VSCodium, no empty pane) are therefore also in the
settings a new user starts with, `/etc/skel/.config/VSCodium/User/settings.json`.

Before it has read any theme, the editor fills its window with a plain
colour, dark unless told otherwise. Those settings tell it to follow the
desktop (`window.autoDetectColorScheme`), so the empty window is light on
a light desktop and dark on a dark one, and the Zernel theme that follows
(Emerald or Obsidian) has the same lightness, with no flash of the other
in between.

One step remains on the very first start of a user. The editor knows the
colours of a theme only once it has read its extensions, and remembers
them from then on. The first time, it shows its own plain light colours
(a grey title bar and a purple status bar) for a few seconds before the
Zernel colours.

**The wallet.** The editor asks the desktop's wallet for a place to keep
secrets. The live session signs in without a password, so there is
nothing to open a wallet with, and the wallet service would answer with a
set-up wizard and hold the editor up while it waits. The live image
therefore turns the wallet off (`/etc/xdg/kwalletrc`, written by
`build-iso.sh`). That file is not part of an installed system, which
opens its wallet with the password given at sign-in.

With the wallet off, the editor has nowhere safe to keep a secret. A key
entered for a model server in the live session is held in memory, is not
written to disk, and is gone when the editor is closed. The editor says so
with a notice about the keyring the first time a key is entered.

On the live image in a virtual machine, the first start after booting
showed the window after 6 to 18 seconds and the first-start guide after 14
to 28, depending on how much of the disc had been read by then. Later
starts take about five seconds.

The editor and the add-ons are named by version and SHA-256 in
`fetch-editor.sh`, and a download that does not match is refused. Moving
to a newer release means changing both there, after reading its licence.
After that, the editor is updated like the rest of the system: the image
carries VSCodium's own package source (`/etc/apt/sources.list.d/vscodium.sources`,
with its signing key), and the Zernel packages come from the Zernel
repository. Both are described in [upgrade.md](upgrade.md). An update of
VSCodium keeps the Zernel name and pictures, as described above. The
other extensions can be updated from the Extensions view, which uses the
Open VSX registry.

Microsoft's extension marketplace, Pylance and Remote-SSH are not used:
their terms allow them only in Microsoft's own builds.

## Look

The editor follows the desktop: on a light desktop it uses Zernel
Emerald (deep green window chrome, pale green side panes, white content),
on a dark one Zernel Obsidian (near-black content, amber for what is
active). Changing the desktop's colours changes the editor's at once,
without a restart. A third theme, Zernel Lattice, has the blue of the
Lattice Glass desktop, and can be picked under Preferences, Color Theme,
like the editor's own themes, which are all still there.

All three are written from the colours in `design/tokens.json` by
`look/build-theme.js`, which fails if any text in them is too faint to
read (4.5 to 1).

Along the status bar, next to the count of problems, are buttons for what
ML Studio is used for most: **Run** (the open Python file, as an
experiment), **Runs** (the Runs Table), **Datasets**, **Talk to a Model**
and **ML Tools**. The setting `zernel.toolbar.show` hides them.

The arrangement is that of a classic development environment: lists on
the right, tool tabs above them, the menu in the title bar, terminal and
output along the bottom. Each of these is a default and can be changed in
Settings.
