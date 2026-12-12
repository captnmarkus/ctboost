# Working on CTBoost

Read [agent.md](agent.md) for the shared project constraints, build checks
and release process. Preserve conditional-inference split selection and the
conditional evaluation of candidate features.

Use the [development guide](docs/development.md) to build the native module.
When changing prediction or training, test the affected path with a fresh
model and a saved model. Check [compatibility](docs/reference/compatibility.md)
before changing model metadata or exported scorers.
