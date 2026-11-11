## A run is your script, with a record

Choose **Run File as Experiment** from the run button above a Python file,
from its right-click menu, or from the Command Palette. ML Studio asks for
the arguments of the script and starts it in the terminal:

```
zernel run train.py --epochs 10 --lr 0.001
```

The script runs as it always does. Around it, zernel keeps:

| What | Where it comes from |
|---|---|
| The log | Everything the script prints |
| Metrics | Values the script prints, such as `loss: 0.42` or `accuracy=0.91` |
| Settings | The named arguments, here `epochs` and `lr` |
| Git commit | The commit of the folder the run started in |

Values of arguments that look like secrets, such as `--api-key`, are not kept.

Nothing has to be added to the script. To stop a run, press Ctrl+C in its
terminal. It is then listed as Interrupted, with everything it recorded so far.
