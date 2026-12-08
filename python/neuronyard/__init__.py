"""NeuronYard training harness.

The harness owns everything that the dashboard shows: progress, time left,
devices, checkpoints, versions and comparisons. Each AI supplies one file,
ai.py, that follows the contract in CONTRACT.md. Nothing in ai.py can change
how progress is reported.
"""
