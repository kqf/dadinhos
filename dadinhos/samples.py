import json
import pathlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any, Generic, TypeVar

from dacite import Config, from_dict
from dataclasses_json import dataclass_json

RelativeXYXY = tuple[float, float, float, float]


@dataclass_json
@dataclass
class Annotation:
    bbox: RelativeXYXY
    label: str
    score: float = float("nan")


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


def resolve_relative_file_names(
    samples: list[Sample[T]],
    path: pathlib.Path,
) -> list[Sample[T]]:
    folder = path.parent

    def resolve(file_name: str) -> str:
        # Don't prepend the folder twice, e.g. for re-saved samples
        if pathlib.Path(file_name).is_relative_to(folder):
            return file_name
        return str(folder / file_name)

    return [replace(s, file_name=resolve(s.file_name)) for s in samples]


def load_samples(
    path: pathlib.Path | str,
    # mypy can't infer the correct type from defaults
    sample_type: type[Sample[Any]] = Sample[Annotation],  # type: ignore
    patch: Callable[
        [list[Sample[Any]], pathlib.Path], list[Sample[Any]]
    ] = resolve_relative_file_names,
) -> list[Sample[Any]]:
    path = pathlib.Path(path)
    with path.open(encoding="utf-8") as f:
        df = json.load(f)
    return patch([deserialize(x, sample_type) for x in df], path)
