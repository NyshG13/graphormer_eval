"""Experiment runners.

This file makes ``scripts`` a *regular* package rather than a namespace
directory. Without it, any installed distribution that ships its own top-level
``scripts`` package (several research repos do) shadows this directory, and
``python -m scripts.struct_sparse.<module>`` fails with
``No module named 'scripts.struct_sparse'`` even from this folder: a regular
package on sys.path beats a namespace portion regardless of order.
"""
