import csv
import gzip

import pandas as pd

from mico_network.data_io import ROOT_DIR

OUT = ROOT_DIR / "outputs/p6_1c"
OLD = ROOT_DIR / "outputs/p6/results"


def test_archive_pairing_and_potential_answers():
    ids = list(pd.read_csv(OLD.parent / "design/qwen3.csv", index_col=0, nrows=0))
    with gzip.open(OLD / "profiles.csv.gz", "rt") as pf, gzip.open(OUT / "routes.csv.gz", "rt") as rf:
        profiles, routes = csv.reader(pf), csv.reader(rf)
        next(profiles)
        next(routes)
        for count, p in enumerate(profiles, 1):
            answers = dict(zip(ids, p[4], strict=True))
            for name in ("GigaChat Full", "GigaChat Strict"):
                r = next(routes)
                assert r[:4] == p[:3] + [name]
                q = r[4].split("|")
                assert len(set(q)) == len(q) == 12
                assert r[5] == "".join(answers[x] for x in q)
                assert len(r[6]) == 12
        assert count == 79200 and next(routes, None) is None


def test_paired_means_and_frozen_baselines():
    frame = pd.read_csv(OUT / "summary.csv")
    old = pd.read_csv(OLD / "summary.csv")
    pd.testing.assert_frame_equal(frame.iloc[:len(old)], old)
    primary = frame.query("scope == 'gaps' and subset == 'all' and mode == 'A' and budget == 8")
    assert len(primary) == 7 and set(primary.n_scenarios) == {396}
    scores = primary.set_index("strategy").root_recall
    pairs = pd.read_csv(OUT / "paired.csv").query(
        "scope == 'gaps' and subset == 'all' and mode == 'A' and budget == 8")
    assert len(pairs) == 2
    for p in pairs.itertuples():
        assert abs(scores[p.left] - scores[p.right] - p.root_recall) < 2e-9
        assert abs(p.wins + p.ties + p.losses - 1) < 2e-9
