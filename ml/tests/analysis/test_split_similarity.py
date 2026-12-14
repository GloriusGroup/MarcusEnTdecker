from ml.analysis import split_similarity
from ml.training.splits import morgan_fingerprints


def test_nearest_neighbours_counts_training_molecules_above_the_threshold():
    train = morgan_fingerprints(["c1ccccc1CCO", "c1ccccc1CCO", "CCCCCCCC"])
    test = morgan_fingerprints(["c1ccccc1CCO", "O=C=O"])
    nn, count = split_similarity.nearest_neighbours(test, train)
    assert nn[0] == 1.0 and count.tolist() == [2, 0]
    assert nn[1] < split_similarity.DISTANT_TC
