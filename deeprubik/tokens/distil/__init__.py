"""One network, many puzzles, each taught by its own teacher (docs/universal_network.md, the multi-puzzle test).

``catalog``   the puzzles that can be learned, and sets of them
``config``    every lever of a run, in five groups
``states``    which states to learn from: walks, the teacher's searches, the student's own
``pools``     labelled states, and how batches are drawn from them
``losses``    what the student is fitted to
``steering``  which puzzles and rungs get the training
``measure``   how good the student is: move choices on held-out states, and whole searches
``run``       the training run that ties them together
"""
