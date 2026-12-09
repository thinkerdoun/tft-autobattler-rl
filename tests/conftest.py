"""환경 버전 픽스처. 기본은 config.ENV_VERSION(1). `TFTRL_ENV_VERSION=2 uv run pytest`면 전체를 v2로 돌린다
(config가 환경 변수를 읽는다, v2.1은 3). 버전에 의존하는 테스트는 아래 `v1`/`v2`/`v3` 픽스처로 버전을 고정한다."""
import pytest

from tftrl import config


@pytest.fixture
def v1(monkeypatch):
    monkeypatch.setattr(config, "ENV_VERSION", 1)


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.setattr(config, "ENV_VERSION", 2)


@pytest.fixture
def v3(monkeypatch):
    monkeypatch.setattr(config, "ENV_VERSION", 3)
