from fraud_detection import config


def test_root_contiene_pyproject():
    assert (config.ROOT / "pyproject.toml").exists()


def test_capas_dentro_de_data():
    for path in (config.BRONZE_CSV, config.SILVER_FILE, config.GOLD_FILE):
        assert config.DATA_DIR in path.parents
