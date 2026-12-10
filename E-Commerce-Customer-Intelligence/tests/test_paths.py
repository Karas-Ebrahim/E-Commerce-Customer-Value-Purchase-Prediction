from src import config


def test_raw_directory_name_is_case_correct():
    assert config.RAW_DIR.exists() and config.RAW_DIR.name == "csv"
    assert len(list(config.RAW_DIR.glob("*.csv"))) == 9


def test_all_declared_paths_exist():
    for p in (config.PROCESSED_PATH, config.UNPROCESSED_PATH, config.ENCODERS_PATH, config.MODEL_PATH,
              config.MODEL_INFO_PATH, config.MODEL_COMPARISON_PATH):
        assert p.exists(), p
