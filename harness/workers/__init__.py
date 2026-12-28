"""Policy processes for the `worker` engine (harness/engines/worker.py), one per model.

Each loads one model once and answers requests over a pipe until it is told to stop, so a
model stays resident across the runs of a block. The Python ones run in their model's own
environment, so nothing here may import the controller's dependencies.
"""
