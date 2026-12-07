"""The operator harness: a dataflow unit in a slot with an input stream, a resident-memory
read port and an output stream, called once per operator call from a model's forward pass
(README.md; contract harness.md, section *operator*; runtime: ``agentsparse.runtime``)."""
