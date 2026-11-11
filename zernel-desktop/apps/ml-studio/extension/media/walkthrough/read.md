## One page for each run

The **Runs** list in the Zernel side bar shows the most recent runs, each
with its state in words: Running, Done, Failed or Interrupted.

Open a run to see:

- each metric as a chart over the run, drawn against steps when the script
  prints them and against time otherwise
- the last value of every metric
- the settings the script was started with
- the log, one click away

While a run is going, its page and its row in the list keep up with it.

### Comparing

Choose **Compare with Another Run** on a run. The two are drawn in the same
charts, and the tables show what each measured last and which settings
differ. ML Studio says what changed and by how much. It does not say which
run is better: whether lower or higher is good depends on the metric.
