"""primenet - what depth does a frozen neural network need to decide PRIMES?

The project has three tracks:

* ``baselines``  - non-neural reference algorithms. Nothing gets reported
  without these; the published literature's central failure is omitting them.
* ``construct``  - deterministic Miller-Rabin compiled into frozen network
  weights. Exact by construction, depth O(k) for k-bit inputs.
* ``models``     - the learned tracks: fixed-depth nets (which provably cannot
  decide primality at unbounded bit-length) and the learned modular-multiply
  block that gets composed into the looped decider.
"""

__version__ = "0.1.0"
