# swissjura3d

Code that reads the swissJURA3D section sheets of swisstopo and matches the faults between
neighbouring sections. **Florian Wellmann** wrote it for the project *swissjura3d-gempy*. The two
modules `faults.py` and `pdfsection.py` are copied here without changes (commit 7f0b2f3)
under the EUPL-1.2, the licence of GemPy.

These pages of the GemPy documentation use it:

- `examples/examples/real/Swiss_Jura.py`
- `examples/how_to/questions/j10_leave_out_a_section.py`
- `examples/how_to/structures/k11_detail_with_micro_points.py`

It is not part of the `gempy` package. It needs `numpy`, `shapely` and `pymupdf`. The sheets are
not included: the pages download them from swisstopo.
