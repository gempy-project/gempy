import dataclasses
import hashlib
import sys
import warnings

from typing import Sequence

import numpy as np


def structural_element_hasher(i: int, name: str, hash_length: int = 8) -> int:
    # Get the last 'hash_length' digits from the hash
    name_hash = int(hashlib.md5(name.encode('utf-8')).hexdigest(), 16) % (10 ** hash_length)
    return i * (10 ** hash_length) + name_hash


def resolve_ids_from_names(name_id_map: dict[str, int], names: Sequence[str]) -> np.ndarray:
    """Map each name to its id.

    Args:
        name_id_map (dict[str, int]): Mapping between structural element names and ids.
        names (Sequence[str]): Structural element name of each data point.

    Returns:
        np.ndarray: The id of each data point, in the order of ``names``.

    Raises:
        ValueError: If any name is not in ``name_id_map``, listing the unknown and the available names.
    """
    try:
        return np.array([name_id_map[name] for name in names])
    except KeyError:
        unknown_names = [str(name) for name in dict.fromkeys(names) if name not in name_id_map]
        raise ValueError(
            f"Unknown structural element name(s) {unknown_names}. "
            f"Available names: {list(name_id_map)}. "
            f"Names must match exactly between surface points, orientations and name_id_map."
        ) from None


def generate_ids_from_names(name_id_map, names, x):
    name_id_map = name_id_map or {name: structural_element_hasher(i, name) for i, name in enumerate(np.unique(names))}
    if isinstance(names, str):
        ids = np.repeat(resolve_ids_from_names(name_id_map, [names]), len(x))
    elif isinstance(names, Sequence) or isinstance(names, np.ndarray):
        ids = resolve_ids_from_names(name_id_map, names)
    elif type(names).__module__.startswith('pandas') and type(names).__name__ == 'StringArray':
        ids = resolve_ids_from_names(name_id_map, names)
    else:
        raise TypeError(f"Names should be a string or a NumPy array, not {type(names)}")
    return ids, name_id_map


def ids_as_stored(name_id_map) -> dict[str, int]:
    """The ids of a map as the tables hold them: 32-bit integers, which wrap for the hashed ids of large models."""
    return {name: int(np.array(id_).astype(np.int32)) for name, id_ in (name_id_map or {}).items()}


def match_orientations_to_surface_points(surface_points: 'SurfacePointsTable', orientations: 'OrientationsTable') -> 'OrientationsTable':
    """Return orientations whose ids are those of the surface points with the same name. The input is not modified."""
    surface_ids = ids_as_stored(surface_points.name_id_map)
    orientation_names = {id_: name for name, id_ in ids_as_stored(orientations.name_id_map).items()}
    ids_with_points = set(surface_points.ids.tolist())

    ids = orientations.ids.copy()
    for id_ in np.unique(orientations.ids).tolist():
        name = orientation_names.get(id_)
        rows = orientations.ids == id_
        matched_id = surface_ids.get(name, id_)
        ids[rows] = matched_id

        label = f"'{name}'" if name is not None else f"id {id_}"
        if matched_id not in ids_with_points:
            warnings.warn(f"Ignoring {rows.sum()} orientation(s) of {label}: the surface points table has no points "
                          f"for that surface.", stacklevel=3)
        elif name is not None and name not in surface_ids:
            surface = next((n for n, i in surface_ids.items() if i == id_), id_)
            warnings.warn(f"The surface points table has no surface named {label}. Its {rows.sum()} orientation(s) "
                          f"are used for '{surface}', which has the same id ({id_}).", stacklevel=3)

    if np.array_equal(ids, orientations.ids):
        return orientations

    data = orientations.data.copy()
    data['id'] = ids
    return dataclasses.replace(orientations, data=data, name_id_map=surface_points.name_id_map)
