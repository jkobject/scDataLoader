"""Exercise local loading and distributed sampling without downloading data."""

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from scipy.sparse import csr_matrix
from torch.utils.data import DataLoader

from scdataloader import Collator, SimpleAnnDataset
from scdataloader.datamodule import RankShardSampler
from scdataloader.preprocess import binning, is_log1p


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("how", ["all", "some", "most expr", "random expr"])
def test_load_batch(sparse, how):
    """Keep model gene offsets, encoded labels and full depth across selections."""
    counts = np.array([[0, 3, 1], [0, 0, 0]], dtype=np.float32)
    adata = AnnData(np.zeros_like(counts))
    adata.layers["counts"] = csr_matrix(counts) if sparse else counts
    adata.obs["species"] = ["mouse", "mouse"]
    adata.obs["cell"] = ["a", "b"]
    dataset = SimpleAnnDataset(
        adata,
        obs_to_output=["species", "cell"],
        layer="counts",
        encoder={"species": {"mouse": 1}, "cell": {"a": 5, "b": 7}},
    )
    collator = Collator(
        organisms=["human", "mouse"],
        genedf=pd.DataFrame(
            {"organism": ["human", "mouse", "mouse", "mouse"]},
            index=["h", "m1", "m2", "m3"],
        ),
        organism_name="species",
        org_to_id={"human": 0, "mouse": 1},
        class_names=["cell"],
        how=how,
        max_len=2,
        genelist=["m1", "m3"] if how == "some" else [],
        norm_to=8,
    )
    batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collator)))
    assert batch["class"].tolist() == [[5], [7]]
    assert batch["depth"].tolist() == [4, 0]
    genes = batch["genes"].numpy()
    assert genes.shape == (2, 3 if how == "all" else 2)
    assert np.all((genes >= 1) & (genes <= 3))
    if how == "some":
        assert genes[0].tolist() == [1, 3]
    else:
        assert 2 in genes[0]
    assert len(set(genes[1])) == genes.shape[1]
    expected = np.take_along_axis(counts, genes - 1, axis=1) * 2
    np.testing.assert_array_equal(batch["x"].numpy(), expected)


def test_collate_neighbors():
    """Keep neighbor genes aligned without mutating the original sample."""
    collator = Collator(
        organisms=["mouse"],
        organism_name="species",
        genedf=pd.DataFrame({"organism": "mouse"}, index=["a", "b", "c"]),
        valid_genes=["b", "c"],
        how="most expr",
        max_len=2,
        norm_to=4,
    )
    sample = {
        "species": "mouse",
        "X": np.array([0, 2, 0]),
        "knn_cells": np.array([[0, 0, 8], [0, 2, 0], [0, 0, 1]]),
    }
    batch = collator([sample, sample])
    assert sample["knn_cells"].shape == (3, 3)
    assert batch["genes"].tolist() == [[1, 0], [1, 0]]
    assert batch["knn_cells"][0].tolist() == [[16, 0], [0, 4], [2, 0]]


def test_binning():
    """Zero cells remain untransformed and bin zero stays reserved."""
    counts = np.array([[0, 0, 0], [0, 1, 2]], dtype=np.float32)
    assert not is_log1p(AnnData(counts[:1]))
    np.testing.assert_array_equal(binning(counts[0], 3), counts[0])
    np.testing.assert_array_equal(binning(counts[1], 3), [0, 1, 2])


@pytest.mark.parametrize("n", [1, 7, 8])
def test_rank_shards(monkeypatch, n):
    """Simulate distributed ranks, including workers assigned zero samples."""
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    indices = []
    for rank in range(4):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        sampler = RankShardSampler(n)
        assert len(sampler) == len(list(sampler))
        indices.extend(sampler)
    assert indices == list(range(n))


@pytest.mark.parametrize("parallel", [False, True])
def test_mapped_collection(tmp_path, parallel):
    """Read the same columns from dense and sparse H5AD shards in both modes."""
    from scdataloader.mapped import MappedCollection

    paths = [tmp_path / "dense.h5ad", tmp_path / "sparse.h5ad"]
    counts = np.array([[0, 3, 1], [2, 0, 4]], dtype=np.float32)
    for path, matrix in zip(paths, [counts, csr_matrix(counts)]):
        adata = AnnData(matrix)
        adata.obs["label"] = pd.Categorical(["a", "b"])
        adata.write_h5ad(path)
    collection = MappedCollection(paths, parallel=parallel, obs_keys=["label"])
    try:
        assert collection.shape == (4, 3)
        assert collection[0]["label"] == collection[2]["label"]
        assert collection[0]["label"] != collection[1]["label"]
        for i in range(4):
            np.testing.assert_array_equal(collection[i]["X"], counts[i % 2])
    finally:
        collection.close()


@pytest.mark.parametrize("split", [True, False])
def test_data_module_splits(tmp_path, monkeypatch, split):
    """Read disjoint shards for testing and train only on the declared indices."""
    from unittest.mock import Mock

    from scdataloader import DataModule, datamodule

    # Stub only the database lookup and use real H5AD files and samplers.
    collection = Mock()
    artifacts = []
    for i in range(2):
        path = tmp_path / f"{i}.h5ad"
        adata = AnnData(np.arange(i * 4 + 1, i * 4 + 5, dtype=np.float32)[:, None])
        adata.obs["organism_ontology_term_id"] = pd.Categorical(["mouse"] * 4)
        adata.write_h5ad(path)
        artifacts.append(Mock(path=path, suffix=path.suffix))
    collection.filter.return_value.first.return_value.artifacts.all.return_value = (
        artifacts
    )
    monkeypatch.setattr(datamodule.ln, "Collection", collection)
    module = DataModule(
        collection_name="test",
        genedf=pd.DataFrame({"organism": ["mouse"]}, index=["0"]),
        assays_to_drop=[],
        how="all",
        batch_size=8,
        sampler_workers=1,
        n_samples_per_epoch=8,
        test_split=4 if split else 0,
        validation_split=1 if split else 0,
    )
    module.setup()
    train = set(module.idx_full + 1)
    assert len(train) == (3 if split else 8)
    assert set(next(iter(module.train_dataloader()))["depth"].tolist()) <= train
    assert set(next(iter(module.predict_dataloader()))["depth"].tolist()) == train
    if split:
        assert module.test_datasets == [str(artifacts[1].path)]
        assert next(iter(module.test_dataloader()))["depth"].tolist() == [5, 6, 7, 8]
        validation = set(next(iter(module.val_dataloader()))["depth"].tolist())
        assert validation | train == {1, 2, 3, 4}


def test_cli_preprocess(monkeypatch):
    """Check optional integer, list and boolean parsing through the entry point."""
    from unittest.mock import Mock

    from scdataloader import __main__ as cli

    registry = Mock()
    registry.filter.return_value.first.return_value.artifacts.all.return_value = []
    processor = Mock()
    monkeypatch.setattr(cli.ln, "Collection", registry)
    monkeypatch.setattr(cli, "LaminPreprocessor", processor)
    monkeypatch.setattr(
        "sys.argv",
        "scdataloader preprocess --name demo --binning 4 --do_postp=False "
        "--batch_keys a b --organisms mouse human".split(),
    )
    cli.main()
    options = processor.call_args.kwargs
    assert options["binning"] == 4
    assert options["do_postp"] is False
    assert options["batch_keys"] == ["a", "b"]
    assert options["organisms"] == ["mouse", "human"]
