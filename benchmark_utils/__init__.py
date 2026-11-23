from benchopt import BaseDataset


def time_index(timestep):
    """A ``timestep`` parameter as an index on the time axis.

    None (all frames), an int (one frame), or a ``"start:stop[:step]"``
    string, turned into the matching slice.
    """
    if isinstance(timestep, str):
        return slice(*(int(p) if p else None for p in timestep.split(":")))
    return timestep


def _is_choice(value, values):
    """``value in values``; a ``range`` also accepts what ``time_index``
    takes: None (all), or a ``"start:stop[:step]"`` selecting some frames."""
    if not isinstance(values, range):
        return value in values
    try:
        index = time_index(value)
        picked = values if index is None else values[index]
    except (TypeError, ValueError, IndexError):
        return False
    return isinstance(picked, int) or len(picked) > 0


class ChoicesDataset(BaseDataset):
    """A dataset whose categorical parameters have a known set of values.

    Subclasses list them in ``choices = {param: values}``. benchopt then
    expands ``param=all`` to every value, and configs with a value outside
    the set are skipped, with the valid values as the reason.

    Values valid only together go under a coupled key,
    ``{"a, b": [(a0, b0), ...]}``: ``a=all`` expands to the distinct ``a``
    values and configs whose ``(a, b)`` is not listed are skipped.
    """

    choices = {}

    @classmethod
    def get_all_parameter_values(cls, name):
        for key, values in cls.choices.items():
            names = [n.strip() for n in key.split(",")]
            if names == [name]:
                return values
            if name in names:
                i = names.index(name)
                return tuple(dict.fromkeys(v[i] for v in values))
        return None

    def skip(self):
        for name in self.parameters:
            values = self.get_all_parameter_values(name)
            value = getattr(self, name)
            if values is not None and not _is_choice(value, values):
                shown = values if isinstance(values, range) else list(values)
                return f"{name}={value!r} is not one of {shown}"
        for key, values in self.choices.items():
            if "," in key:
                value = tuple(getattr(self, n.strip()) for n in key.split(","))
                if value not in values:
                    return f"({key})={value!r} is not one of {list(values)}"
        return None
