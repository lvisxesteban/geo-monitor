
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def signals():
    """Carga el listado de señales desde signals_catalog.yaml."""
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "config" / "signals_catalog.yaml"

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config["signals"]


# Campos obligatorios de cada señal
REQUIRED_FIELDS = [
    "signal_id",
    "display_name",
    "block",
    "domain",
    "table_name",
    "column_name",
    "invert_polarity",
    "units",
    "role",
    "what_it_measures",
    "why_it_is_here",
    "cleaning_applied",
    "system_verdict",
    "human_guide",
]

REQUIRED_HUMAN_GUIDE_FIELDS = [
    "what_is_it",
    "why_in_system",
    "earthquake_link",
    "normal_values",
    "alert_values",
]


def test_signals_list_is_not_empty(signals):
    assert isinstance(signals, list)
    assert len(signals) > 0


def test_all_signals_have_required_fields(signals):
    """Comprueba que todas las señales tengan sus campos obligatorios."""
    for index, signal in enumerate(signals):
        for field in REQUIRED_FIELDS:
            assert field in signal, (
                f"Señal en posición {index}: falta el campo '{field}'"
            )


def test_all_signals_have_data(signals):
    """Comprueba que ningún campo obligatorio esté vacío o sea nulo."""
    for index, signal in enumerate(signals):
        for field in REQUIRED_FIELDS:
            value = signal[field]

            if field == "invert_polarity":
                continue

            assert value is not None, (
                f"Señal en posición {index}: '{field}' es None"
            )

            if isinstance(value, str):
                assert value.strip() != "", (
                    f"Señal en posición {index}: '{field}' está vacío"
                )


def test_all_human_guide_fields_have_data(signals):
    """Comprueba que human_guide tenga todos sus campos completos."""
    for index, signal in enumerate(signals):
        human_guide = signal["human_guide"]

        assert isinstance(human_guide, dict), (
            f"Señal en posición {index}: human_guide debe ser un diccionario"
        )

        for field in REQUIRED_HUMAN_GUIDE_FIELDS:
            assert field in human_guide, (
                f"Señal en posición {index}: falta human_guide.{field}"
            )

            value = human_guide[field]

            assert value is not None and str(value).strip() != "", (
                f"Señal en posición {index}: human_guide.{field} está vacío"
            )


def test_signal_ids_are_unique(signals):
    """Comprueba que no existan signal_id duplicados."""
    ids = [signal["signal_id"] for signal in signals]

    assert len(ids) == len(set(ids)), (
        "Existen signal_id duplicados en el listado"
    )


def test_signal_ids_are_not_empty(signals):
    """Comprueba que todos los IDs tengan contenido."""
    for index, signal in enumerate(signals):
        signal_id = signal["signal_id"]

        assert isinstance(signal_id, str) and signal_id.strip(), (
            f"Señal en posición {index}: signal_id inválido o vacío"
        )


def test_invert_polarity_is_boolean(signals):
    """Comprueba que invert_polarity sea estrictamente booleano."""
    for index, signal in enumerate(signals):
        value = signal["invert_polarity"]

        assert type(value) is bool, (
            f"Señal en posición {index}: "
            f"invert_polarity debe ser boolean, recibió {value!r}"
        )
