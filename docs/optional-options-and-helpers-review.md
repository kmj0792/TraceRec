# Optional Options and Helper Functions Review

The fixes for the optional options and helper functions are already included
in the repository history through merge commit `1a41416`.

- Neighbor statistics are collected only when requested (`4d2c915`).
- The unsupported `point` walk type is rejected (`5f91656`), and incompatible
  path lengths are validated (`5920b71`).
- Binary sampling probabilities are returned by `find_before()` (`2a7a43c`).
- Random-walk helpers handle the `find_before()` return values and packed walk
  completion (`d068cf1`, `b1f19a2`).
- Empty neighbor arrays and missing side features are handled in the relevant
  helpers (`1e018c4`, `11ace23`).

This review checks the existing source and commit history. It does not repeat
the original CPU checks or validate full training results. The original issue
and its historical discussion are available at
https://github.com/kmj0792/TraceRec/issues/1.
