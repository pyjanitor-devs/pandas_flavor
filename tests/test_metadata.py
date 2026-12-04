"""Property tests for metadata preserved by registered pandas methods.

Generated DataFrame and Series inputs check that registered DataFrame,
Series, and GroupBy methods keep ``_metadata`` values, keep a separate
copy of ``attrs``, keep the subclass, and leave the input unchanged.
A handful of examples cover returns that are not a same-kind frame.
"""

from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames, range_indexes, series

import pandas_flavor as pf
from pandas_flavor.register import attrs_match, preserve_registered_metadata

CHECK = settings(
    max_examples=20,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


class MetadataFrame(pd.DataFrame):
    """DataFrame subclass that propagates ``myvar``."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[MetadataFrame]:
        """Return this subclass."""
        return MetadataFrame


class MetadataSeries(pd.Series):
    """Series subclass that propagates ``myvar``."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[MetadataSeries]:
        """Return this subclass."""
        return MetadataSeries


class ListsAttrs(pd.DataFrame):
    """Subclass that names ``attrs`` inside ``_metadata``."""

    _metadata = ["attrs", "myvar"]

    @property
    def _constructor(self) -> type[ListsAttrs]:
        """Return this subclass."""
        return ListsAttrs


class TwoFields(pd.DataFrame):
    """Subclass with a metadata name that is never assigned."""

    _metadata = ["myvar", "missing"]

    @property
    def _constructor(self) -> type[TwoFields]:
        """Return this subclass."""
        return TwoFields


class BareFrame(pd.DataFrame):
    """Subclass that leaves ``_constructor`` at the pandas default."""

    _metadata = ["myvar"]


class EchoFrame(pd.DataFrame):
    """Subclass whose constructor returns the calling instance."""

    _metadata = ["myvar"]

    @property
    def _constructor(self):
        """Return a constructor that echoes this frame."""
        return lambda result: self


class NumberFrame(pd.DataFrame):
    """Subclass whose constructor does not build a frame."""

    _metadata = ["myvar"]

    @property
    def _constructor(self):
        """Return a constructor that yields an integer."""
        return lambda result: 1


class StrictFrame(pd.DataFrame):
    """Subclass whose constructor requires column ``x``."""

    _metadata = ["myvar"]

    @property
    def _constructor(self):
        """Return a constructor that rejects frames without ``x``."""

        def construct(data: pd.DataFrame) -> StrictFrame:
            """Build a frame when column ``x`` is present."""
            frame = pd.DataFrame(data)
            if "x" not in frame.columns:
                raise ValueError("Strict needs column x")
            return StrictFrame(frame)

        return construct


class BoomFinalize(pd.DataFrame):
    """Subclass whose ``__finalize__`` raises."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[BoomFinalize]:
        """Return this subclass."""
        return BoomFinalize

    def __finalize__(self, other, method=None, **kwargs):
        """Raise instead of copying metadata."""
        del other, method, kwargs
        raise RuntimeError("finalize failed")


class FillsOnCopy(pd.DataFrame):
    """Subclass whose ``copy`` sets a metadata name the source never had."""

    _metadata = ["myvar", "extra"]

    @property
    def _constructor(self) -> type[FillsOnCopy]:
        """Return this subclass."""
        return FillsOnCopy

    def copy(self, deep: bool = True) -> FillsOnCopy:
        """Copy and set ``extra``."""
        copied = pd.DataFrame.copy(self, deep=deep)
        copied.extra = 1
        return copied


class ShareAttrsOnCopy(pd.DataFrame):
    """Subclass whose ``copy`` reuses the source ``attrs`` dict."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[ShareAttrsOnCopy]:
        """Return this subclass."""
        return ShareAttrsOnCopy

    def copy(self, deep: bool = True) -> ShareAttrsOnCopy:
        """Copy and share ``attrs`` by identity."""
        copied = pd.DataFrame.copy(self, deep=deep)
        copied.attrs = self.attrs
        return copied


class UncopyableFrame(pd.DataFrame):
    """Subclass whose ``copy`` always fails."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[UncopyableFrame]:
        """Return this subclass."""
        return UncopyableFrame

    def copy(self, deep: bool = True) -> UncopyableFrame:
        """Refuse to copy."""
        del deep
        raise RuntimeError("no copy")


class ReturnsSelf(pd.DataFrame):
    """Subclass whose ``copy`` returns the same object."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[ReturnsSelf]:
        """Return this subclass."""
        return ReturnsSelf

    def copy(self, deep: bool = True) -> ReturnsSelf:
        """Return this frame."""
        del deep
        return self


class NoConstructor(pd.DataFrame):
    """Subclass whose constructor is not callable."""

    _metadata = ["myvar"]
    _constructor = None


class FinalizeNone(pd.DataFrame):
    """Subclass whose ``__finalize__`` returns ``None``."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[FinalizeNone]:
        """Return this subclass."""
        return FinalizeNone

    def __finalize__(self, other, method=None, **kwargs):
        """Return ``None`` instead of copying metadata."""
        del other, method, kwargs
        return None


class ShareAttrs(pd.DataFrame):
    """Subclass whose ``__finalize__`` reuses the input ``attrs`` dict."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[ShareAttrs]:
        """Return this subclass."""
        return ShareAttrs

    def __finalize__(self, other, method=None, **kwargs):
        """Assign ``other.attrs`` by identity."""
        del method, kwargs
        self.attrs = other.attrs
        self.myvar = other.myvar
        return self


class Unequal:
    """Value whose equality check always fails."""

    def __eq__(self, other: object) -> bool:
        """Raise on every comparison."""
        del other
        raise ValueError("not comparable")


class TracingBox:
    """Context that records the value returned to the caller."""

    def __enter__(self) -> TracingBox:
        """Enter the context."""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Leave the context."""

    def handle_start_method_call(self, name, signature, args, kwargs):
        """Return the original arguments."""
        del name, signature
        return args, kwargs

    def handle_end_method_call(self, ret) -> None:
        """Store ``ret``."""
        self.seen = ret


class NullBox:
    """Context manager that enters as ``None``."""

    def __enter__(self) -> None:
        """Enter the context."""
        return None

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Leave the context."""


def attrs_strategy() -> st.SearchStrategy[dict]:
    """Build ``attrs`` mappings with a nested list."""
    return st.fixed_dictionaries(
        {
            "history": st.lists(st.integers(min_value=0, max_value=3), max_size=2),
            "source": st.text(alphabet="abc", max_size=4),
        }
    )


def stamp(obj, myvar: int, attrs: dict, strict: bool):
    """Attach generated metadata and maybe forbid duplicate labels."""
    obj.myvar = myvar
    obj.attrs = attrs
    if strict:
        obj = obj.set_flags(allows_duplicate_labels=False)
    return obj


@st.composite
def metadata_frames(draw) -> MetadataFrame:
    """Draw a ``MetadataFrame`` with generated cells and metadata."""
    raw = draw(
        data_frames(
            columns=[
                column("a", dtype=int),
                column("g", elements=st.sampled_from(["x", "y"])),
            ],
            index=range_indexes(min_size=1, max_size=4),
        )
    )
    frame = MetadataFrame(raw)
    return stamp(
        frame,
        draw(st.integers(min_value=-20, max_value=20)),
        draw(attrs_strategy()),
        draw(st.booleans()),
    )


@st.composite
def metadata_series(draw) -> tuple[MetadataSeries, list[str]]:
    """Draw a ``MetadataSeries`` and a grouper of the same length."""
    size = draw(st.integers(min_value=1, max_value=4))
    raw = draw(
        series(
            elements=st.integers(min_value=-5, max_value=5),
            dtype=int,
            index=range_indexes(min_size=size, max_size=size),
        )
    )
    obj = stamp(
        MetadataSeries(raw.to_numpy(), index=raw.index),
        draw(st.integers(min_value=-20, max_value=20)),
        draw(attrs_strategy()),
        draw(st.booleans()),
    )
    labels = draw(
        st.lists(st.sampled_from(["x", "y"]), min_size=len(obj), max_size=len(obj))
    )
    return obj, labels


def snapshot_state(obj: pd.DataFrame | pd.Series) -> dict:
    """Capture metadata and values before a registered call."""
    return {
        "myvar": obj.myvar,
        "attrs": deepcopy(obj.attrs),
        "values": obj.to_numpy().tolist(),
        "columns": list(obj.columns) if isinstance(obj, pd.DataFrame) else None,
        "strict": obj.flags.allows_duplicate_labels is False,
    }


def assert_preserved(origin, result, before: dict) -> None:
    """Check subclass, metadata, a detached attrs copy, and the input."""
    assert type(result) is type(origin)
    assert result is not origin
    assert result.myvar == before["myvar"]
    assert result.attrs == before["attrs"]
    assert result.attrs is not origin.attrs
    result.attrs["history"] = [*result.attrs["history"], "done"]
    assert origin.myvar == before["myvar"]
    assert origin.attrs == before["attrs"]
    assert origin.to_numpy().tolist() == before["values"]
    if before["columns"] is not None:
        assert list(origin.columns) == before["columns"]
    if before["strict"]:
        assert result.flags.allows_duplicate_labels is False
        assert origin.flags.allows_duplicate_labels is False


def registered(decorator, name: str, body):
    """Register ``body`` as a pandas method called ``name``."""

    def method(*args, **kwargs):
        """Call ``body``."""
        return body(*args, **kwargs)

    method.__name__ = name
    return decorator(method)


def share_caller_attrs(df: pd.DataFrame) -> pd.DataFrame:
    """Return the subclass using the caller's ``attrs`` dict."""
    out = type(df)(df)
    out.myvar = df.myvar
    out.attrs = df.attrs
    return out


def clear_attrs(df: pd.DataFrame) -> pd.DataFrame:
    """Return the subclass with ``myvar`` set and ``attrs`` empty."""
    out = type(df)(df)
    out.myvar = df.myvar
    out.attrs = {}
    return out


def plain_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a plain copy of ``df``."""
    return pd.DataFrame(df)


def plain_series(obj: pd.Series) -> pd.Series:
    """Return a plain copy of a series."""
    return pd.Series(obj.to_numpy(), index=obj.index)


def tagged_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a plain frame whose attrs name the method."""
    out = pd.DataFrame(df)
    out.attrs["via"] = "method"
    return out


def tagged_series(obj: pd.Series) -> pd.Series:
    """Return a plain series whose attrs name the method."""
    out = pd.Series(obj.to_numpy(), index=obj.index)
    out.attrs["via"] = "method"
    return out


def bumped(df: pd.DataFrame) -> pd.DataFrame:
    """Return the subclass with ``myvar`` increased and its own attrs."""
    out = type(df)(df)
    out.myvar = df.myvar + 1
    out.attrs["via"] = "method"
    return out


def cleared(df: pd.DataFrame) -> pd.DataFrame:
    """Return the subclass with ``myvar`` set to ``None``."""
    out = type(df)(df)
    out.myvar = None
    return out


def rewrapped(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the subclass from the cell values and copy nothing else."""
    return type(df)(df.to_numpy(), columns=list(df.columns))


registered(pf.register_dataframe_method, "rebuild_plain_frame", plain_frame)
registered(pf.register_series_method, "rebuild_plain_series", plain_series)
registered(
    pf.register_dataframe_groupby_method,
    "rebuild_grouped_frame",
    lambda grouped: pd.DataFrame(grouped.obj),
)
registered(
    pf.register_series_groupby_method,
    "rebuild_grouped_series",
    lambda grouped: plain_series(grouped.obj),
)
registered(pf.register_dataframe_method, "echo_frame", lambda df: df)
registered(pf.register_dataframe_method, "echo_copy", lambda df: df.copy())
registered(pf.register_dataframe_method, "share_caller_attrs", share_caller_attrs)
registered(pf.register_dataframe_method, "clear_attrs", clear_attrs)
registered(
    pf.register_dataframe_groupby_method,
    "echo_grouped_frame",
    lambda grouped: grouped.obj,
)
registered(pf.register_dataframe_method, "return_none", lambda df: None)
registered(
    pf.register_dataframe_method,
    "return_payload",
    lambda df: {"n": int(len(df))},
)
registered(
    pf.register_dataframe_method,
    "frame_as_series",
    lambda df: pd.Series(df.iloc[:, 0].to_numpy()),
)
registered(
    pf.register_series_method,
    "series_as_frame",
    lambda series: pd.DataFrame({"v": series.to_numpy()}),
)
registered(pf.register_dataframe_method, "tag_frame", tagged_frame)
registered(pf.register_series_method, "tag_series", tagged_series)
registered(pf.register_dataframe_method, "bump_myvar", bumped)
registered(pf.register_dataframe_method, "clear_myvar", cleared)
registered(pf.register_dataframe_method, "rewrap_frame", rewrapped)
registered(
    pf.register_dataframe_method,
    "return_other_frame",
    lambda df, other: other,
)


def plain_with_method_attrs(df: pd.DataFrame) -> pd.DataFrame:
    """Return a plain frame that sets its own ``attrs``."""
    del df
    out = pd.DataFrame({"y": [1]})
    out.attrs["mine"] = 1
    out.attrs["k"] = 9
    return out


def frame_without_x(df: pd.DataFrame) -> pd.DataFrame:
    """Return a plain frame that has no column ``x``."""
    del df
    return pd.DataFrame({"y": [1]})


registered(
    pf.register_dataframe_method,
    "plain_with_method_attrs",
    plain_with_method_attrs,
)
registered(pf.register_dataframe_method, "frame_without_x", frame_without_x)


@CHECK
@given(frame=metadata_frames())
def test_dataframe_method_preserves_metadata(frame: MetadataFrame) -> None:
    """A plain DataFrame result keeps subclass metadata and leaves the input alone."""
    before = snapshot_state(frame)
    result = frame.rebuild_plain_frame()
    assert_preserved(frame, result, before)
    assert result.to_numpy().tolist() == before["values"]


@CHECK
@given(series_case=metadata_series())
def test_series_method_preserves_metadata(series_case: tuple) -> None:
    """A plain Series result keeps subclass metadata and does not mutate the input."""
    obj, _labels = series_case
    before = snapshot_state(obj)
    result = obj.rebuild_plain_series()
    assert_preserved(obj, result, before)
    assert result.to_numpy().tolist() == before["values"]


@CHECK
@given(frame=metadata_frames())
def test_dataframe_groupby_method_preserves_metadata(frame: MetadataFrame) -> None:
    """A DataFrameGroupBy method keeps the grouped frame's metadata."""
    before = snapshot_state(frame)
    result = frame.groupby("g", sort=False).rebuild_grouped_frame()
    assert_preserved(frame, result, before)


@CHECK
@given(series_case=metadata_series())
def test_series_groupby_method_preserves_metadata(series_case: tuple) -> None:
    """A SeriesGroupBy method keeps the grouped series' metadata."""
    obj, labels = series_case
    before = snapshot_state(obj)
    result = obj.groupby(labels, sort=False).rebuild_grouped_series()
    assert_preserved(obj, result, before)


def test_none_and_non_pandas_results_pass_through() -> None:
    """``None`` and a non-pandas result are returned unchanged."""
    frame = MetadataFrame({"a": [1, 2], "g": ["x", "y"]})
    frame.myvar = 2
    frame.attrs = {"history": [], "source": "survey"}
    assert frame.return_none() is None
    assert frame.return_payload() == {"n": 2}
    assert frame.myvar == 2
    assert frame.attrs == {"history": [], "source": "survey"}


def test_cross_kind_results_gain_unset_metadata() -> None:
    """A result of the other pandas kind keeps its class and gains metadata."""
    frame = MetadataFrame({"a": [3, 4], "g": ["x", "y"]})
    frame.myvar = 2
    frame.attrs = {"history": [], "source": "survey"}
    series_result = frame.frame_as_series()
    assert type(series_result) is pd.Series
    assert series_result.myvar == 2
    assert series_result.attrs == {"history": [], "source": "survey"}
    assert series_result.attrs is not frame.attrs
    series_result.attrs["history"].append("done")
    assert frame.attrs["history"] == []

    series = MetadataSeries([1, 2])
    series.myvar = 5
    series.attrs = {"history": [1], "source": "survey"}
    frame_result = series.series_as_frame()
    assert type(frame_result) is pd.DataFrame
    assert frame_result.myvar == 5
    assert frame_result.attrs == {"history": [1], "source": "survey"}
    assert series.myvar == 5
    assert series.attrs == {"history": [1], "source": "survey"}


def test_exact_pandas_objects_keep_attrs_the_method_set() -> None:
    """An exact DataFrame or Series keeps the ``attrs`` the method produced."""
    frame = pd.DataFrame({"a": [1], "g": ["x"]})
    frame.attrs["source"] = "survey"
    tagged = frame.tag_frame()
    assert type(tagged) is pd.DataFrame
    assert tagged.attrs == {"via": "method"}
    assert frame.attrs == {"source": "survey"}

    series = pd.Series([1, 2])
    series.attrs["source"] = "survey"
    tagged_series = series.tag_series()
    assert type(tagged_series) is pd.Series
    assert tagged_series.attrs == {"via": "method"}
    assert series.attrs == {"source": "survey"}


def test_subclass_result_keeps_values_the_method_set() -> None:
    """Metadata the method sets on a subclass result is not overwritten."""
    frame = MetadataFrame({"a": [1], "g": ["x"]})
    frame.myvar = 2
    frame.attrs = {"history": [], "source": "survey"}
    out = frame.bump_myvar()
    assert type(out) is MetadataFrame
    assert out.myvar == 3
    assert out.attrs == {"via": "method"}
    assert frame.myvar == 2
    assert frame.attrs == {"history": [], "source": "survey"}


def test_none_metadata_is_replaced_with_the_caller_value() -> None:
    """A ``None`` metadata value left by an intermediate is filled in."""
    frame = MetadataFrame({"a": [1], "g": ["x"]})
    frame.myvar = 2
    out = frame.clear_myvar()
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert frame.myvar == 2


def test_same_subclass_fills_omitted_metadata() -> None:
    """Returning the subclass without metadata still copies it, separately."""
    frame = MetadataFrame({"a": [1, 1], "g": ["x", "y"]})
    frame.myvar = 2
    frame.attrs = {"history": [], "source": "survey"}
    frame = frame.set_flags(allows_duplicate_labels=False)
    out = frame.rewrap_frame()
    assert type(out) is MetadataFrame
    assert out is not frame
    assert out.myvar == 2
    assert out.attrs == {"history": [], "source": "survey"}
    assert out.attrs is not frame.attrs
    out.attrs["history"].append("done")
    assert frame.attrs["history"] == []
    assert out.flags.allows_duplicate_labels is False
    assert frame.flags.allows_duplicate_labels is False
    assert frame.myvar == 2


def test_returning_another_frame_does_not_mutate_it() -> None:
    """A method that returns another frame leaves that frame unchanged."""
    caller = MetadataFrame({"a": [1]})
    caller.myvar = 2
    caller.attrs = {"history": [1], "source": "survey"}
    other = MetadataFrame({"b": [3]})
    other.myvar = None
    other.attrs.clear()
    out = caller.return_other_frame(other)
    assert other.myvar is None
    assert other.attrs == {}
    assert caller.myvar == 2
    assert caller.attrs == {"history": [1], "source": "survey"}
    assert out is not other
    assert out is not caller
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert out.attrs["source"] == "survey"
    assert out.attrs["history"] == [1]
    out.attrs["history"].append("done")
    assert other.attrs == {}
    assert caller.attrs["history"] == [1]


def test_finalize_error_propagates() -> None:
    """A finalizer that raises reaches the caller."""
    frame = BoomFinalize({"a": [1]})
    frame.myvar = 6
    frame.attrs["source"] = "survey"
    with pytest.raises(RuntimeError, match="finalize failed"):
        frame.rebuild_plain_frame()
    assert frame.myvar == 6
    assert frame.attrs == {"source": "survey"}


def test_copy_keeps_a_metadata_value_it_created() -> None:
    """A non-empty metadata value created by ``copy`` is not removed."""
    caller = MetadataFrame({"a": [1]})
    caller.myvar = 2
    caller.attrs = {"history": [], "source": "survey"}
    other = FillsOnCopy({"b": [1]})
    other.myvar = None
    out = caller.return_other_frame(other)
    assert other.myvar is None
    assert out is not other
    assert out.extra == 1
    assert out.myvar == 2


def test_shared_attrs_on_copy_are_detached() -> None:
    """An ``attrs`` dict reused by ``copy`` is replaced with a deep copy."""
    caller = MetadataFrame({"a": [1]})
    caller.myvar = 2
    caller.attrs = {"history": [1], "source": "survey"}
    caller = caller.set_flags(allows_duplicate_labels=False)
    other = ShareAttrsOnCopy({"b": [1]})
    other.myvar = 4
    other.attrs["history"] = []
    out = caller.return_other_frame(other)
    assert out is not other
    assert out.myvar == 4
    assert out.flags.allows_duplicate_labels is False
    assert other.flags.allows_duplicate_labels is True
    out.attrs["history"].append("done")
    assert other.attrs["history"] == []
    assert caller.attrs["history"] == [1]


def test_uncopyable_result_raises() -> None:
    """A copy failure while attaching metadata reaches the caller."""
    caller = MetadataFrame({"a": [1]})
    caller.myvar = 2
    caller.attrs = {"history": [1], "source": "survey"}
    other = UncopyableFrame({"b": [3]})
    other.myvar = None
    with pytest.raises(RuntimeError, match="no copy"):
        caller.return_other_frame(other)
    assert other.myvar is None
    assert other.attrs == {}
    assert caller.myvar == 2
    assert caller.attrs == {"history": [1], "source": "survey"}


def test_copy_that_returns_the_same_object_raises() -> None:
    """A copy that is not a new object is an error."""
    caller = MetadataFrame({"a": [1]})
    caller.myvar = 2
    caller.attrs = {"history": [1]}
    other = ReturnsSelf({"b": [1]})
    other.myvar = None
    with pytest.raises(RuntimeError, match="Could not copy"):
        caller.return_other_frame(other)
    assert other.myvar is None
    assert caller.attrs == {"history": [1]}
    assert caller.myvar == 2


def test_constructor_error_propagates() -> None:
    """A constructor that raises reaches the caller."""
    frame = StrictFrame({"x": [1]})
    frame.myvar = 4
    frame.attrs["source"] = "survey"
    with pytest.raises(ValueError, match="Strict needs column x"):
        frame.frame_without_x()
    assert frame.myvar == 4
    assert frame.attrs == {"source": "survey"}


def test_plain_argument_is_rebuilt_as_the_caller_subclass() -> None:
    """A plain DataFrame argument comes back as the caller's subclass."""
    caller = MetadataFrame({"a": [1]})
    caller.myvar = 2
    caller.attrs = {"history": [1], "k": 1}
    other = pd.DataFrame({"y": [1]})
    other.attrs["mine"] = 1
    other.attrs["k"] = 9
    out = caller.return_other_frame(other)
    assert type(out) is MetadataFrame
    assert out is not other
    assert list(other.columns) == ["y"]
    assert other.attrs == {"mine": 1, "k": 9}
    assert "myvar" not in other.__dict__
    assert out.myvar == 2
    assert out.attrs["mine"] == 1
    assert out.attrs["k"] == 9
    assert out.attrs["history"] == [1]
    out.attrs["history"].append("done")
    out.attrs["mine"] = 5
    assert caller.attrs == {"history": [1], "k": 1}
    assert other.attrs == {"mine": 1, "k": 9}


def test_wrapper_deep_copies_attrs_once() -> None:
    """The subclass path deep-copies ``attrs`` once, then leaves them detached."""
    calls = {"n": 0}
    real = pf.register.deepcopy

    def counted(value, *args, **kwargs):
        """Count deep copies made by the wrapper."""
        calls["n"] += 1
        return real(value, *args, **kwargs)

    pf.register.deepcopy = counted
    try:
        frame = MetadataFrame({"a": [1]})
        frame.myvar = 2
        frame.attrs = {"history": [1], "k": 1}
        calls["n"] = 0
        rebuilt = frame.rebuild_plain_frame()
        assert calls["n"] == 1
        assert rebuilt.attrs == {"history": [1], "k": 1}
        rebuilt.attrs["history"].append("done")
        assert frame.attrs["history"] == [1]

        calls["n"] = 0
        overlaid = frame.plain_with_method_attrs()
        assert calls["n"] == 1
        assert overlaid.attrs["mine"] == 1
        assert overlaid.attrs["k"] == 9
        assert overlaid.attrs["history"] == [1]
        overlaid.attrs["history"].append("done")
        assert frame.attrs["history"] == [1]

        calls["n"] = 0
        shared = frame.share_caller_attrs()
        assert calls["n"] == 1
        assert shared is not frame
        assert shared.attrs == {"history": [1], "k": 1}
        shared.attrs["history"].append("z")
        assert frame.attrs["history"] == [1]

        calls["n"] = 0
        filled = frame.clear_attrs()
        assert calls["n"] == 1
        assert filled.attrs == {"history": [1], "k": 1}
        filled.attrs["history"].append("z")
        assert frame.attrs["history"] == [1]

        calls["n"] = 0
        copied = frame.echo_copy()
        assert calls["n"] == 0
        assert copied is not frame
        assert copied.myvar == 2
        assert copied.attrs == {"history": [1], "k": 1}
        copied.attrs["history"].append("x")
        assert frame.attrs["history"] == [1]
    finally:
        pf.register.deepcopy = real


def test_rebuild_keeps_attrs_the_method_set() -> None:
    """Rebuilding a subclass keeps attrs keys the method set."""
    frame = MetadataFrame({"x": [1]})
    frame.myvar = 2
    frame.attrs = {"k": 1, "history": []}
    out = frame.plain_with_method_attrs()
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert out.attrs["mine"] == 1
    assert out.attrs["k"] == 9
    assert out.attrs["history"] == []
    assert out.attrs is not frame.attrs
    out.attrs["history"].append("done")
    assert frame.attrs == {"k": 1, "history": []}
    assert frame.myvar == 2


def test_returning_the_input_does_not_replace_it() -> None:
    """Returning the caller's object does not copy it."""
    frame = MetadataFrame({"a": [1], "g": ["x"]})
    frame.myvar = 1
    assert frame.echo_frame() is frame
    assert frame.groupby("g").echo_grouped_frame() is frame


def test_attrs_listed_in_metadata_stay_a_detached_dict() -> None:
    """``attrs`` named in ``_metadata`` is copied as a dict, not shared."""
    frame = ListsAttrs({"a": [1]})
    frame.myvar = 3
    frame.attrs["history"] = []
    frame.attrs["source"] = "survey"
    out = frame.rewrap_frame()
    assert type(out) is ListsAttrs
    assert out.myvar == 3
    assert out.attrs == {"history": [], "source": "survey"}
    out.attrs["history"].append("done")
    assert frame.attrs["history"] == []
    assert frame.myvar == 3


def test_unset_metadata_name_is_not_invented() -> None:
    """A metadata name the caller never set stays unset."""
    frame = TwoFields({"a": [1]})
    frame.myvar = 4
    out = frame.rewrap_frame()
    assert type(out) is TwoFields
    assert out.myvar == 4
    assert "missing" not in out.__dict__
    assert frame.myvar == 4


def test_plain_instance_metadata_is_copied_without_replacing_method_attrs() -> None:
    """A ``_metadata`` list set on a plain frame is copied onto the result."""
    frame = pd.DataFrame({"a": [1]})
    frame._metadata = ["myvar"]
    frame.myvar = 4
    frame.attrs["source"] = "survey"
    out = frame.tag_frame()
    assert type(out) is pd.DataFrame
    assert out.myvar == 4
    assert "myvar" in out._metadata
    assert out.attrs == {"via": "method"}
    assert frame.myvar == 4
    assert frame.attrs == {"source": "survey"}


def test_string_metadata_is_ignored() -> None:
    """A string ``_metadata`` is not treated as a list of names."""
    frame = pd.DataFrame({"a": [1]})
    frame._metadata = "myvar"
    frame.myvar = 1
    out = frame.tag_frame()
    assert type(out) is pd.DataFrame
    assert out.attrs == {"via": "method"}
    assert "myvar" not in getattr(out, "_metadata", [])


def test_subclass_without_constructor_override_keeps_method_attrs() -> None:
    """Without ``_constructor``, the method's object is kept and metadata is copied."""
    frame = BareFrame({"a": [1]})
    frame.myvar = 6
    frame.attrs["source"] = "survey"
    out = frame.tag_frame()
    assert type(out) is pd.DataFrame
    assert out.myvar == 6
    assert out.attrs == {"via": "method"}
    assert frame.myvar == 6
    assert frame.attrs["source"] == "survey"


def test_constructor_edges_do_not_replace_a_bad_rebuild() -> None:
    """Constructors that cannot build a new frame leave a metadata-filled result."""
    echo = EchoFrame({"a": [1]})
    echo.myvar = 8
    echo.attrs = {"history": [], "source": "survey"}
    echoed = echo.rebuild_plain_frame()
    assert echoed is not echo
    assert echoed.myvar == 8
    assert echoed.attrs == {"history": [], "source": "survey"}
    echoed.attrs["history"].append("done")
    assert echo.attrs["history"] == []

    numbered = NumberFrame({"a": [1]})
    numbered.myvar = 3
    numbered.attrs["source"] = "survey"
    tagged = numbered.tag_frame()
    assert type(tagged) is pd.DataFrame
    assert tagged.myvar == 3
    assert tagged.attrs == {"via": "method"}

    plain = NoConstructor({"a": [1]})
    plain.myvar = 7
    rebuilt = plain.rebuild_plain_frame()
    assert type(rebuilt) is pd.DataFrame
    assert rebuilt.myvar == 7
    assert plain.myvar == 7


def test_finalize_edges_still_copy_metadata() -> None:
    """Finalizers that return None or share attrs still detach the copy."""
    frame = FinalizeNone({"a": [1, 2]})
    frame.myvar = 5
    frame.attrs = {"history": [], "source": "survey"}
    out = frame.rebuild_plain_frame()
    assert isinstance(out, FinalizeNone)
    assert out is not frame
    assert out.myvar == 5
    assert out.attrs == {"history": [], "source": "survey"}
    assert out.attrs is not frame.attrs

    shared = ShareAttrs({"a": [1]})
    shared.myvar = 2
    shared.attrs = {"history": []}
    detached = shared.rebuild_plain_frame()
    assert type(detached) is ShareAttrs
    detached.attrs["history"].append("done")
    assert shared.attrs["history"] == []


def test_attrs_match_ignores_comparison_errors() -> None:
    """Equal ``attrs`` match, and a comparison error counts as different."""
    shared = {"history": []}
    assert attrs_match(shared, shared) is True
    assert attrs_match({"history": []}, {"history": []}) is True
    assert attrs_match({"v": Unequal()}, {"v": Unequal()}) is False


def test_unrelated_sources_pass_through() -> None:
    """Objects that are not pandas frames are returned unchanged."""
    sentinel = object()
    assert preserve_registered_metadata(sentinel, 1) == 1
    assert preserve_registered_metadata(sentinel, None) is None


def test_tracing_path_preserves_metadata_and_reports_it() -> None:
    """The tracing callback observes the metadata-preserving result."""

    def factory(name, args, kwargs) -> TracingBox:
        """Build a tracing context."""
        del name, args, kwargs
        factory.box = TracingBox()
        return factory.box

    pf.register.method_call_ctx_factory = factory
    try:
        frame = MetadataFrame({"a": [1], "g": ["x"]})
        frame.myvar = 2
        out = frame.rebuild_plain_frame()
        assert type(out) is MetadataFrame
        assert out.myvar == 2
        assert factory.box.seen is out
        assert frame.myvar == 2
    finally:
        pf.register.method_call_ctx_factory = None


def test_tracing_context_that_enters_as_none_still_preserves_metadata() -> None:
    """A tracing context whose enter returns ``None`` still preserves metadata."""

    def factory(name, args, kwargs) -> NullBox:
        """Build a context that enters as ``None``."""
        del name, args, kwargs
        return NullBox()

    pf.register.method_call_ctx_factory = factory
    try:
        frame = MetadataFrame({"a": [1], "g": ["x"]})
        frame.myvar = 2
        out = frame.rebuild_plain_frame()
        assert type(out) is MetadataFrame
        assert out.myvar == 2
        assert frame.myvar == 2
    finally:
        pf.register.method_call_ctx_factory = None
