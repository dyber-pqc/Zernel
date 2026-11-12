## ML tools, installed for you alone

No ML tools come with the Zernel image. **ML Tools** opens a page that
lists the ones `zernel install` knows, and says which are installed. It is
also in the Command Palette, and behind the tools button above the Runs
list.

| | |
|---|---|
| Install | Installs that tool. What happens is shown in the terminal |
| Remove | Takes it out again |
| The lines at the top | Where the tools go, and whether an NVIDIA GPU was found |

Python tools go into one environment of your own, `~/.zernel/ml-env`.
Nothing needs administrator rights and the Python of the system is not
changed. ML Studio and `zernel run` use that environment once it exists.

On a machine without an NVIDIA GPU, PyTorch, JAX, TensorFlow and FAISS are
installed in their builds for the processor, which are much smaller.

**Ollama** is a model server. It is installed for you alone as well, and
listens on this machine only. It has no models at first: **Fetch a model**
under Model servers gets one by name.

The same from a terminal:

```
zernel install --list
zernel install pytorch
```
