"""Simulate the DNA in a jar of pond water: reads from many species, mixed.

Modeled on environmental DNA (eDNA) surveys: a lab copies the same short
stretch of one gene out of every organism in the water, then reads each
copy letter by letter. Every read comes from one organism, but nothing
says which. The reads are simulated.

    from pond import Pond

    pond = Pond(seed=0)         # 2000 reads, defaults below
    pond.reads                  # one row per read, one column per position
    pond.evaluate(label)        # your grouping of the reads vs the truth
"""
import numpy as np
import pandas as pd

BASE = np.array(list('ACGT'))


def _drift(seq, q, rng):
    """Each position is redrawn (A, C, G or T, uniformly) with chance q."""
    seq = seq.copy()
    redraw = rng.random(seq.size) < q
    seq[redraw] = rng.integers(0, 4, redraw.sum())
    return seq


class Pond:
    """One simulated jar of pond water.

    The species descend from one ancestor: lineages split at random times
    (each lineage splits at rate 1) until there are n_species, then all
    keep evolving for a while longer, so even the two closest species
    differ at about a fraction `closest` of positions. Each species has a
    few individuals that differ slightly. Species are very unequally
    common. Each read is one individual's gene, plus sequencing errors.

    Attributes you may use:
        reads (pd.DataFrame): (n_reads, read_len) letters A, C, G, T; row
            r is read r, column 'pos1' its first letter, and so on
        n_reads, read_len, error, closest: the parameters below

    Everything starting with an underscore is the hidden truth: peeking at
    it is cheating.
        _species (np.array): (n_reads,) species of each read, 0 .. K - 1
        _abundance (np.array): (K,) fraction of reads from each species
        _gene (np.array): (K, read_len) each species' gene, as 0..3
    """

    def __init__(self, n_reads: int = 2000, read_len: int = 300,
                 n_species: int = None, error: float = .005,
                 closest: float = .04, seed: int = None):
        """Draw one pond.

        Args:
            n_reads (int): reads sequenced
            read_len (int): letters per read
            n_species (int): species in the pond; None draws 6 to 15
            error (float): chance each letter is misread as another
            closest (float): about how different the two closest species
                are, as a fraction of positions
            seed (int): seeds the pond
        """
        rng = np.random.default_rng(seed)
        if n_species is None:
            n_species = int(rng.integers(6, 16))

        # random tree: grow lineages, each splits at rate 1, mutating
        # along every branch; then all evolve `stem` longer
        stem = .5
        rate = closest / (1.25 * stem)
        gene = [rng.integers(0, 4, read_len)]
        born = [0.]
        t = 0.
        while len(gene) < n_species:
            t += rng.exponential(1 / len(gene))
            i = rng.integers(len(gene))
            parent = _drift(gene.pop(i), 1 - np.exp(-rate * (t - born.pop(i))),
                            rng)
            gene += [parent, parent.copy()]
            born += [t, t]
        t += stem
        gene = np.array([_drift(g, 1 - np.exp(-rate * (t - b)), rng)
                         for g, b in zip(gene, born)])

        # individuals, abundance, reads
        n_indiv = 5
        indiv = np.array([[_drift(g, .002, rng) for _ in range(n_indiv)]
                          for g in gene])
        abundance = rng.lognormal(0, 1, n_species)
        abundance /= abundance.sum()
        species = rng.choice(n_species, n_reads, p=abundance)
        read = indiv[species, rng.integers(0, n_indiv, n_reads)]
        misread = rng.random(read.shape) < error
        read[misread] = (read[misread]
                         + rng.integers(1, 4, misread.sum())) % 4

        self.reads = pd.DataFrame(
            BASE[read], columns=[f'pos{j + 1}' for j in range(read_len)])
        self.n_reads = n_reads
        self.read_len = read_len
        self.error = error
        self.closest = closest
        self._species = species
        self._abundance = abundance
        self._gene = gene

    def evaluate(self, label) -> dict:
        """Compare a grouping of the reads with the true species.

        A species is found if one of your groups holds most of its reads
        and is mostly made of it.

        Args:
            label (array-like): (n_reads,) your group for each read, any
                labels (ints, strings, ...)

        Returns:
            score (dict): {'n_species': species with at least one read;
                'n_groups': groups in label;
                'n_found': species found;
                'n_extra': groups that are not a found species;
                'species_reads': (n_species,) reads from each species;
                'species_found': (n_species,) bool, was it found}
        """
        label = np.asarray(label).ravel()
        assert label.size == self.n_reads, 'need one label per read'
        _, label = np.unique(label, return_inverse=True)
        species = np.unique(self._species, return_inverse=True)[1]
        both = np.zeros((species.max() + 1, label.max() + 1), dtype=int)
        np.add.at(both, (species, label), 1)
        match = ((2 * both > both.sum(axis=1, keepdims=True))
                 & (2 * both > both.sum(axis=0, keepdims=True)))
        found = match.any(axis=1)
        return {'n_species': both.shape[0],
                'n_groups': both.shape[1],
                'n_found': int(found.sum()),
                'n_extra': int(both.shape[1] - match.any(axis=0).sum()),
                'species_reads': both.sum(axis=1),
                'species_found': found}
