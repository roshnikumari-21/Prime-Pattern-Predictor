"""Network architectures.

* :mod:`primenet.models.loopnet` - the weight-shared recurrent decider. This is
  the deliverable: frozen weights, depth growing with bit-length, exact.
* :mod:`primenet.models.fixeddepth` - the fixed-depth models used to establish
  the TC^0 barrier empirically.
* :mod:`primenet.models.modmul` - the learnable constant-depth modular-multiply
  block that gets composed into the loop in Phase 4.
"""
