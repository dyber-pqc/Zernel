## Python and notebooks

Zernel ML Studio adds runs, models and GPU memory to the editor. Language
support comes from other extensions:

| Extension | What it adds | Licence |
|---|---|---|
| Python (`ms-python.python`) | Running and debugging Python, environments | MIT |
| Jupyter (`ms-toolsai.jupyter`) | Notebooks in the editor | MIT |

The Zernel image comes with both, and with the Python Debugger and the
Jupyter renderers.

ML tools such as PyTorch are not on the image. In a terminal,
`zernel install pytorch` adds one for you, and `zernel install --list`
shows them all. They go into your Zernel ML environment, `~/.zernel/ml-env`.
Once it exists, ML Studio runs Python files with it, and `zernel run` does
the same.

When a notebook asks for a kernel, choose Python Environments, then
`ml-env`. Before anything is installed, choose `/usr/bin/python3`, the
Python of the system.

Anywhere else, they are downloaded from the extension registry the editor
is set up with, so the step needs a network connection. You can also find
them, and others, in the Extensions view.
