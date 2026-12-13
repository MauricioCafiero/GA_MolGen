"""ga_molgen: a genetic algorithm for molecular generation.

Fragments a seed set into scaffolds (Murcko) and substituents (BRICS, one
attachment point), then evolves scaffold+substituent molecules with a
pluggable fitness test. AutoDock Vina docking against a receptor is the
shipped fitness test.
"""
__version__ = "0.1.0"
