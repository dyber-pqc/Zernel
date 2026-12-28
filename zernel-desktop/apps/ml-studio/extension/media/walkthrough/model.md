## A model, the run that wrote it, and a signature over both

**Save a Model** (above the Models list, or a right click on a checkpoint
in the file list) keeps a checkpoint under a name and a tag. zernel then
does two things by itself.

It looks for the run that wrote the checkpoint: the one that was going in
that folder when the file was last written. With it come the script and
its SHA-256, the commit, the settings and the results. Where no run fits,
or more than one, none is named: nothing is guessed.

It signs the model with your key, where you have one. The signature is
ML-DSA, and it covers every file together with that account of where the
model came from. Without a key, **Sign** on the page of the model offers
to make one.

### What the page of a model tells you

| | |
|---|---|
| Signed, and unchanged | These are the files that were signed |
| Changed since it was signed | A file was changed, added or removed, and which |
| Signed by a key you do not have | It cannot be checked without the signer's public key |
| Not signed | Nothing vouches for these files |

A signature shows that these are the files, and this is the account of
their origin, that the holder of the key signed. It does not show that
the account is true, or that the model is good or safe to load.

Your key is a file in `~/.zernel/pqc`, without a passphrase. Back it up,
and give its public half to whoever is to check your models.

The same from a terminal:

```
zernel model save models/starter.pt --name starter --tag v1
zernel model verify starter:v1
```
