## Try the model, not just its loss

A model is served by a program such as Ollama, vLLM or llama.cpp. ML Studio
looks for these on this machine and lists what answers under **Model
servers**. A model you fine-tuned and serve appears there like any other.

With none on this machine yet, **Install Ollama on this machine** in that
list sets one up for you alone. **Fetch a model** then gets a model for it
by name, and shows how far the download is.

Open a conversation to:

- give the model instructions (the system message) and see how it follows them
- set the temperature and the longest reply
- read each reply as it is written, with its length and speed when the server reports them
- continue the same conversation with another model, to compare them
- let it look at your runs, saved models and data files, and ask it why a
  run diverged or which settings did best

### Asking about your runs

With **Let the model look at your runs, saved models and data files**
on, the model asks zernel through tools that only read. Each thing it
looked up is listed above its reply, with what it was given, so that you
can check the reply against it. **Ask a Model About This Run**, on a run,
starts such a conversation with a question about that run written for you.

The model has to take tools; most recent ones do. A small model on a
processor reads the numbers right more often than it explains them.

### Where your messages go

Every conversation says so at the top. A server on this machine keeps
everything on it. For a server somewhere else the switch for your runs
starts off: what the tools give would be sent there too. To use a server somewhere else, add its address with
**Add a Model Server**. Its key, if it needs one, is kept with the secrets
of the editor and is sent only to that address.

ML Studio speaks the chat API that these servers share (the address
usually ends in `/v1`). A server that does not speak it cannot be used
here.

Conversations are kept in their tab only. Closing the tab ends them.
