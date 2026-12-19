import hashlib
import json
from zipfile import ZipFile

from movie_rec.data import acquisition
from movie_rec.data.eda_cli import run_eda
from movie_rec.data.validation import validate_dataset


def test_verified_archive_to_eda_report(tmp_path, monkeypatch):
    archive = tmp_path / "synthetic.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(
            "ml-1m/ratings.dat",
            "1::1::5::978300760\n2::2::4::978300761\n1::2::4::978300762\n2::1::3::978300763\n",
        )
        zipped.writestr("ml-1m/users.dat", "1::F::25::0::00123\n2::M::35::1::00000\n")
        zipped.writestr(
            "ml-1m/movies.dat", b"1::Caf\xe9 (2000)::Drama\n2::Example (2000)::Comedy\n"
        )
        zipped.writestr("ml-1m/README", "Synthetic fixture.")
    config = tmp_path / "configs/datasets/ml1m.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps({"id": "ml1m", "source": archive.as_uri(), "raw_dir": "data/raw/ml1m"}),
        encoding="utf-8",
    )
    protocol = tmp_path / "configs/protocols/warm_topk_v1.json"
    protocol.parent.mkdir()
    protocol.write_text(
        json.dumps(
            {
                "split": "global_temporal",
                "fractions": [0.5, 0.25, 0.25],
                "exclude_prior_rated": True,
                "positive_rating_threshold": 4,
                "k": [1],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(acquisition, "_validate_release", validate_dataset)
    monkeypatch.setattr(acquisition, "PUBLISHED_MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    manifest = acquisition.acquire_dataset(config, tmp_path)
    raw = tmp_path / "data/raw/ml1m"
    before = {path.name: acquisition.sha256(path) for path in raw.iterdir()}
    output = tmp_path / "reports"
    report = run_eda(tmp_path, output)
    assert report["descriptive_full"]["overview"]["catalog_density"] == 1
    assert report["source_files"] == manifest["files"]
    assert json.loads((output / "d02_ml1m_summary.json").read_text()) == report
    assert len(report["figures"]) == 10
    assert all(
        acquisition.sha256(output / name) == digest
        for name, digest in report["figure_sha256"].items()
    )
    assert {path.name: acquisition.sha256(path) for path in raw.iterdir()} == before
