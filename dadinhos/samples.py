import json
import pathlib
from dataclasses import asdict, dataclass
from typing import Any, Generic, TypeVar

from dacite import Config, from_dict
from dataclasses_json import dataclass_json

RelativeXYXY = tuple[float, float, float, float]


@dataclass_json
@dataclass
class Annotation:
    bbox: RelativeXYXY
    label: str
    score: float


T = TypeVar("T")


@dataclass_json
@dataclass
class Sample(Generic[T]):
    file_name: str
    annotations: list[T]


def save_samples(path: pathlib.Path, samples: list[Sample]):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in samples], f, indent=4)


def deserialize(
    entry: dict[str, Any],
    sample_type: type[Sample[T]],
) -> Sample[T]:
    return from_dict(
        data_class=sample_type,
        data=entry,
        config=Config(cast=[tuple]),
    )


def load_samples(
    path: pathlib.Path | str,
    # mypy can't infer the correct type from defaults
    sample_type: type[Sample[Any]] = Sample[Annotation],  # type: ignore
) -> list[Sample[Any]]:
    with open(path) as f:
        df = json.load(f)
    return [deserialize(x, sample_type) for x in df]
