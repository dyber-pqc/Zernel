## A project is a folder

**New ML Project** asks for a name and makes this, in `~/zernel-projects`
unless you choose another place:

| | |
|---|---|
| `train.py` | A training script that runs as it is |
| `zernel.toml` | The settings of the project |
| `data/` | For datasets |
| `models/` | For checkpoints |

The script trains on made-up points, so that there is something to run
before your own data is here. Where PyTorch is installed it is a small
network trained with PyTorch. Otherwise it needs nothing but Python.

The editor opens a folder it has not seen before in Restricted Mode and
asks whether you trust it. That question is the editor's own, and ML
Studio cannot answer it for you. Once you have said yes, the script is
open and ML Studio asks for the arguments to run it with: press Enter for
none, and it runs as an experiment.

The same from a terminal:

```
zernel init my-experiment
```
