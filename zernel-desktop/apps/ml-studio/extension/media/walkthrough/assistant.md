## An assistant that can stay on this machine

This step installs **Continue** (`Continue.continue`, Apache-2.0) after
asking. Continue adds chat, edits and completions to the editor. It is a
separate project, not part of Zernel.

Continue has no model of its own. You choose where it sends your code:

- **To a model on this machine.** Nothing leaves it. Install a model server
  with `zernel install ollama`, fetch a model with `ollama pull`, and select
  it in Continue. How good the answers are depends on the model and on the
  GPU it runs on.
- **To a service you have an account with.** Better answers from larger
  models, and your code is sent to that service.

ML Studio does not set either up for you and sends nothing anywhere itself.
