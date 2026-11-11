## Measured, or not shown

**GPU memory** lists the memory in use on each GPU of this machine. The
figures come from `zerneld`, which reads them from the NVIDIA driver.

| The list says | What it means |
|---|---|
| GPU 0, 4.0 GiB of 24.0 GiB in use | A measurement of this machine |
| GPU telemetry is off | `zerneld` is not running. It starts by itself once the NVIDIA driver is installed |
| No NVIDIA driver on this machine | `zerneld` is running and found no driver |
| Simulated | `zerneld` was started with `--simulate`. The figures are invented |

There is no figure for a machine that has nothing to measure.

Timings of CUDA calls and of data loading are not shown anywhere in ML
Studio: nothing in Zernel measures them yet.
