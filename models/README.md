# Models

A model is one directory with three files, loaded with `Model::from_dir(dir)` (Rust), `fh_model_load(dir)` (C) or
fetched by the page for `engine.loadModel` (browser): `graph.json` (the operation graph), `flyhighfg.json` (the
manifest: tensor offsets, shapes and the `meta` block with the training step, K range, render sampler and, in format 2,
the visibility classes and `lifted_iterations`) and `flyhighfg.bin` (little-endian f16 weights). The format is
described in [docs/model-format.md](../docs/model-format.md).

Three models ship. FlyHighFG (this directory, 776 k parameters) is the one the examples and tools load by default.
FlyHighFG2 (`flyhighfg2/`, 768 k) is the model for games and video: a global match for large motion, a fourth
visibility class for pixels unmoved in both sources and, in realtime mode, a learned bend of the motion path
(`contrail`). Its pair stage costs more. FlyHighFG2s (`flyhighfg2s/`, 245 k) is its light version: the same design
without the global match, with the bend computed instead of learned. A host whose FlyHighFG2 Stream settles below the
480-line stage (`internal_height` in the stream report after the warm-up) can run FlyHighFG2s instead, whose cheaper
pair stage keeps a larger picture on the same GPU.

`models.json` lists the three models. The engine does not read it; it is the human-readable catalogue and the file
the model test checks against the manifests, so the two cannot drift. Point `FH_MODEL_DIR` (CLI, player) or the load call at any directory
with the three files to run another checkpoint, including your own (converter specification in
docs/model-format.md).

The weights are licensed separately from the code: [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md) (CC BY-NC 4.0).
