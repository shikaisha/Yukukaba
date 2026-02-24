"""
tests/conftest.py — pytest 共通フィクスチャ・スキップ設定

yukukaba_core (Rust ビルド) や pulp が環境にない場合でも
pytest が適切にスキップできるようにする。
"""
import importlib.util
import pytest


def _is_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


# マーカー定義
def pytest_configure(config):
    config.addinivalue_line("markers", "requires_rust: tests needing yukukaba_core (maturin build)")
    config.addinivalue_line("markers", "requires_pulp: tests needing pulp ILP solver")


# スキップ用フィクスチャ
@pytest.fixture(autouse=False)
def require_rust():
    if not _is_available("yukukaba_core"):
        pytest.skip("yukukaba_core not built (run: cd yukukaba-core && maturin develop)")


@pytest.fixture(autouse=False)
def require_pulp():
    if not _is_available("pulp"):
        pytest.skip("pulp not installed (run: pip install pulp)")


# グローバルスキップ: yukukaba_core が見つからない場合は test_env.py を全スキップ
def pytest_collection_modifyitems(items):
    for item in items:
        if "test_env" in str(item.fspath):
            if not _is_available("yukukaba_core"):
                item.add_marker(pytest.mark.skip(
                    reason="yukukaba_core not built (run: cd yukukaba-core && maturin develop)"
                ))
        if "test_engine" in str(item.fspath):
            if not _is_available("pulp"):
                item.add_marker(pytest.mark.skip(
                    reason="pulp not installed (run: pip install pulp)"
                ))
