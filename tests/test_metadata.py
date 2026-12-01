"""Tests for metadata preserved by registered pandas methods."""

from __future__ import annotations

import functools

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

import pandas_flavor as pf
from pandas_flavor.register import attrs_match, preserve_registered_metadata


class MetadataFrame(pd.DataFrame):
    """DataFrame subclass with one ``_metadata`` attribute."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[MetadataFrame]:
        """Return the subclass constructor.

        Returns:
            The ``MetadataFrame`` class.
        """
        return MetadataFrame


class MetadataSeries(pd.Series):
    """Series subclass with one ``_metadata`` attribute."""

    _metadata = ["myvar"]

    @property
    def _constructor(self) -> type[MetadataSeries]:
        """Return the subclass constructor.

        Returns:
            The ``MetadataSeries`` class.
        """
        return MetadataSeries


class AttrsOnlyFrame(pd.DataFrame):
    """DataFrame subclass that stores its extra state in ``attrs``."""

    @property
    def _constructor(self) -> type[AttrsOnlyFrame]:
        """Return the subclass constructor.

        Returns:
            The ``AttrsOnlyFrame`` class.
        """
        return AttrsOnlyFrame


class SiteFrame(pd.DataFrame):
    """DataFrame subclass whose constructor requires ``site``."""

    _metadata = ["site"]

    def __init__(self, *args: object, site: str, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.site = site

    @property
    def _constructor(self):
        """Return a constructor that keeps ``site``.

        Returns:
            A partial ``SiteFrame`` constructor bound to this site.
        """
        return functools.partial(type(self), site=self.site)


class OtherFrame(pd.DataFrame):
    """DataFrame subclass unrelated to ``MetadataFrame``."""

    _metadata = ["other"]

    @property
    def _constructor(self) -> type[OtherFrame]:
        """Return the subclass constructor.

        Returns:
            The ``OtherFrame`` class.
        """
        return OtherFrame


def metadata_frame() -> MetadataFrame:
    """Build the frame used by the pyjanitor ``complete`` report.

    Returns:
        A ``MetadataFrame`` with ``myvar`` and ``attrs`` set.
    """
    frame = MetadataFrame(
        {
            "Year": [1999, 2000, 2004, 1999, 2004],
            "Taxon": ["S", "S", "S", "A", "A"],
            "Abundance": [4, 5, 2, 1, 8],
        }
    )
    frame.myvar = 2
    frame.attrs["source"] = "survey"
    frame.attrs["history"] = []
    return frame


def complete_like(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Expand observed pairings of ``columns`` and left-join ``frame``.

    This mirrors the reshape at the end of pyjanitor ``complete``: build a
    plain grid, merge the original rows back, and return a plain DataFrame.
    The registration wrapper is what puts the subclass and its metadata
    back on that result.

    Args:
        frame: Frame whose column pairings should be completed.
        columns: Columns whose observed values form the grid.

    Returns:
        A plain DataFrame with one row per pairing.
    """
    plain = pd.DataFrame(frame)
    combos: pd.DataFrame | None = None
    for column in columns:
        values = plain[[column]].drop_duplicates()
        combos = values if combos is None else combos.merge(values, how="cross")
    if combos is None:
        return pd.DataFrame(plain)
    merged = combos.merge(plain, how="left", on=columns)
    return pd.DataFrame(merged)


def test_issue_1473_method_chain_keeps_metadata() -> None:
    """``regvar`` metadata survives a later method that returns a plain frame."""

    @pf.register_dataframe_method
    def regvar_issue(df: pd.DataFrame) -> pd.DataFrame:
        """Attach ``myvar`` by returning a subclass.

        Args:
            df: Input frame.

        Returns:
            A ``MetadataFrame`` with ``myvar`` set.
        """
        obj = MetadataFrame(df)
        obj.myvar = 2
        return obj

    @pf.register_dataframe_method
    def reshape_issue(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain frame, as ``complete`` does after its merge.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame copy of the first row.
        """
        return pd.DataFrame(df.iloc[:1])

    @pf.register_dataframe_method
    def read_myvar(df: pd.DataFrame) -> int:
        """Return the ``myvar`` metadata attribute.

        Args:
            df: Input frame.

        Returns:
            The value of ``myvar``.
        """
        return df.myvar

    frame = pd.DataFrame(
        {
            "Year": [1999, 2000, 2004, 1999, 2004],
            "Taxon": ["S", "S", "S", "A", "A"],
            "Abundance": [4, 5, 2, 1, 8],
        }
    )
    out = frame.regvar_issue().reshape_issue()
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert read_myvar(out) == 2
    assert frame.regvar_issue().reshape_issue().read_myvar() == 2


def test_dataframe_method_preserves_subclass_metadata() -> None:
    """A plain DataFrame result keeps the calling subclass and ``_metadata``."""

    @pf.register_dataframe_method
    def rebuild_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Return a new plain frame with the same cells.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = metadata_frame()
    original = pd.DataFrame(frame).copy()
    out = frame.rebuild_frame()
    assert type(out) is MetadataFrame
    assert out is not frame
    assert out.myvar == 2
    assert_frame_equal(pd.DataFrame(out), original)
    assert frame.myvar == 2
    assert list(frame.columns) == ["Year", "Taxon", "Abundance"]


def test_dataframe_method_preserves_attrs_without_sharing() -> None:
    """``attrs`` are copied onto the subclass result and not shared."""

    @pf.register_dataframe_method
    def rebuild_frame_attrs(df: pd.DataFrame) -> pd.DataFrame:
        """Return a new plain frame.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = metadata_frame()
    out = frame.rebuild_frame_attrs()
    assert out.attrs == {"source": "survey", "history": []}
    assert out.myvar == 2
    out.attrs["history"].append("done")
    assert frame.attrs["history"] == []
    assert frame.attrs is not out.attrs


def test_attrs_only_subclass_keeps_type_and_attrs() -> None:
    """A subclass with no ``_metadata`` keeps its type and ``attrs``."""

    @pf.register_dataframe_method
    def rebuild_attrs_only(df: pd.DataFrame) -> pd.DataFrame:
        """Return a new plain frame.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame({"k": [1, 2]})

    frame = AttrsOnlyFrame({"k": [1]})
    frame.attrs["source"] = "survey"
    out = frame.rebuild_attrs_only()
    assert type(out) is AttrsOnlyFrame
    assert out.attrs == {"source": "survey"}
    assert out.attrs is not frame.attrs
    assert out["k"].tolist() == [1, 2]


def test_constructor_hook_supplies_required_argument() -> None:
    """``_constructor`` is used when the subclass ``__init__`` needs it."""

    @pf.register_dataframe_method
    def rebuild_site(df: pd.DataFrame) -> pd.DataFrame:
        """Return a new plain frame.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = SiteFrame({"k": [1], "v": [7]}, site="north")
    out = frame.rebuild_site()
    assert type(out) is SiteFrame
    assert out.site == "north"
    assert_frame_equal(pd.DataFrame(out), pd.DataFrame(frame))
    assert frame.site == "north"


def test_method_can_set_new_metadata() -> None:
    """Metadata the method sets on a subclass result is not overwritten."""

    @pf.register_dataframe_method
    def bump_myvar(df: pd.DataFrame) -> pd.DataFrame:
        """Return the same subclass with ``myvar`` increased.

        Args:
            df: Input frame.

        Returns:
            A ``MetadataFrame`` whose ``myvar`` is one larger.
        """
        out = MetadataFrame(df)
        out.myvar = df.myvar + 1
        return out

    frame = metadata_frame()
    out = frame.bump_myvar()
    assert type(out) is MetadataFrame
    assert out.myvar == 3
    assert frame.myvar == 2


def test_method_on_plain_frame_can_introduce_subclass() -> None:
    """A plain frame can be upgraded when the method returns a subclass."""

    @pf.register_dataframe_method
    def as_metadata_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Wrap a plain frame and set ``myvar``.

        Args:
            df: Input frame.

        Returns:
            A ``MetadataFrame``.
        """
        out = MetadataFrame(df)
        out.myvar = 9
        return out

    frame = pd.DataFrame({"a": [1]})
    frame.attrs["source"] = "survey"
    out = frame.as_metadata_frame()
    assert type(out) is MetadataFrame
    assert out.myvar == 9
    assert out.attrs == {}


def test_plain_frame_keeps_attrs_produced_by_the_method() -> None:
    """An exact DataFrame keeps the ``attrs`` the method set."""

    @pf.register_dataframe_method
    def tag_plain(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain frame tagged by the method.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame whose ``attrs`` name the method.
        """
        out = pd.DataFrame(df)
        out.attrs["via"] = "method"
        return out

    frame = pd.DataFrame({"x": [1, 1, 2], "y": ["a", "b", "a"], "z": [1, 2, 3]})
    frame.attrs["source"] = "survey"
    out = frame.tag_plain()
    assert type(out) is pd.DataFrame
    assert out.attrs == {"via": "method"}
    assert frame.attrs == {"source": "survey"}


def test_plain_frame_duplicate_label_flag_is_unchanged() -> None:
    """An exact DataFrame keeps the duplicate-label flag the method returned."""

    @pf.register_dataframe_method
    def echo_plain(df: pd.DataFrame) -> pd.DataFrame:
        """Return ``df`` unchanged.

        Args:
            df: Input frame.

        Returns:
            ``df``.
        """
        return df

    frame = pd.DataFrame({"k": [1, 1], "j": ["a", "b"], "v": [1, 2]}).set_flags(
        allows_duplicate_labels=False
    )
    out = frame.echo_plain()
    assert out is frame
    assert out.flags.allows_duplicate_labels is False


def test_subclass_duplicate_label_flag_is_restored() -> None:
    """A subclass result keeps ``allows_duplicate_labels=False``."""

    @pf.register_dataframe_method
    def rebuild_without_flags(df: pd.DataFrame) -> pd.DataFrame:
        """Return a fresh frame that allows duplicate labels.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame built from the cell values.
        """
        return pd.DataFrame(df.to_numpy(), columns=df.columns)

    frame = metadata_frame().set_flags(allows_duplicate_labels=False)
    frame.myvar = 2
    out = frame.rebuild_without_flags()
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert out.flags.allows_duplicate_labels is False
    assert frame.flags.allows_duplicate_labels is False


def test_declared_but_unset_metadata_stays_unset() -> None:
    """A metadata name the caller never set is not invented on the result."""

    class TwoFields(pd.DataFrame):
        """Subclass with one metadata attribute that is never assigned."""

        _metadata = ["myvar", "missing"]

        @property
        def _constructor(self) -> type[TwoFields]:
            """Return the subclass constructor.

            Returns:
                The ``TwoFields`` class.
            """
            return TwoFields

    @pf.register_dataframe_method
    def rewrap_two(df: pd.DataFrame) -> pd.DataFrame:
        """Construct the subclass without copying metadata.

        Args:
            df: Input frame.

        Returns:
            A new subclass instance.
        """
        return type(df)({"a": [1]})

    frame = TwoFields({"a": [1]})
    frame.myvar = 4
    out = frame.rewrap_two()
    assert type(out) is TwoFields
    assert out.myvar == 4
    assert "missing" not in out.__dict__
    assert frame.myvar == 4


def test_none_metadata_is_replaced_with_the_caller_value() -> None:
    """A ``None`` metadata value left by an intermediate is filled in."""

    @pf.register_dataframe_method
    def clear_myvar(df: pd.DataFrame) -> pd.DataFrame:
        """Return the subclass with ``myvar`` set to ``None``.

        Args:
            df: Input frame.

        Returns:
            A subclass instance whose ``myvar`` is ``None``.
        """
        out = type(df)(df)
        out.myvar = None
        return out

    frame = metadata_frame()
    out = frame.clear_myvar()
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert frame.myvar == 2


def test_same_subclass_result_fills_metadata_the_method_omitted() -> None:
    """Returning the subclass without setting metadata still copies it."""

    @pf.register_dataframe_method
    def rewrap_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Construct the subclass and do not set metadata.

        Args:
            df: Input frame.

        Returns:
            A new subclass instance without ``myvar``.
        """
        return type(df)(df.to_numpy(), columns=df.columns)

    frame = metadata_frame()
    out = frame.rewrap_frame()
    assert type(out) is MetadataFrame
    assert out is not frame
    assert out.myvar == 2
    assert out.attrs == {"source": "survey", "history": []}
    out.attrs["history"].append("done")
    assert frame.attrs["history"] == []


def test_sibling_subclass_is_not_replaced() -> None:
    """A method that returns a different subclass keeps that subclass."""

    @pf.register_dataframe_method
    def to_other(df: pd.DataFrame) -> pd.DataFrame:
        """Return an ``OtherFrame``.

        Args:
            df: Input frame.

        Returns:
            An ``OtherFrame`` with ``other`` set.
        """
        out = OtherFrame(df)
        out.other = 1
        return out

    frame = metadata_frame()
    out = frame.to_other()
    assert type(out) is OtherFrame
    assert out.other == 1
    assert out.myvar == 2


def test_registered_method_receives_the_original_object() -> None:
    """The method sees the subclass and its metadata, not a copy."""

    seen: dict[str, pd.DataFrame] = {}

    @pf.register_dataframe_method
    def capture_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Record the object passed into the method.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        seen["df"] = df
        return pd.DataFrame(df)

    frame = metadata_frame()
    out = frame.capture_frame()
    assert seen["df"] is frame
    assert type(out) is MetadataFrame
    assert frame.myvar == 2


def test_none_and_non_pandas_results_pass_through() -> None:
    """``None`` and non-pandas results are returned unchanged."""

    @pf.register_dataframe_method
    def return_none(df: pd.DataFrame) -> None:
        """Return ``None``.

        Args:
            df: Input frame.
        """
        return None

    @pf.register_dataframe_method
    def return_size(df: pd.DataFrame) -> int:
        """Return the row count.

        Args:
            df: Input frame.

        Returns:
            Number of rows.
        """
        return int(len(df))

    @pf.register_dataframe_method
    def return_payload(df: pd.DataFrame) -> dict[str, int]:
        """Return a dictionary.

        Args:
            df: Input frame.

        Returns:
            A dictionary with the row count.
        """
        return {"n": int(len(df))}

    @pf.register_dataframe_method
    def return_columns(df: pd.DataFrame) -> pd.Index:
        """Return the column index.

        Args:
            df: Input frame.

        Returns:
            The columns.
        """
        return df.columns

    frame = metadata_frame()
    assert frame.return_none() is None
    assert frame.return_size() == 5
    assert frame.return_payload() == {"n": 5}
    assert frame.return_columns().tolist() == ["Year", "Taxon", "Abundance"]
    assert frame.myvar == 2


def test_returning_the_same_object_does_not_copy() -> None:
    """A method that returns its input does not replace that object."""

    @pf.register_dataframe_method
    def identity_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Return the input.

        Args:
            df: Input frame.

        Returns:
            ``df``.
        """
        return df

    frame = metadata_frame()
    assert frame.identity_frame() is frame


@pf.register_dataframe_method
def complete_like_frame(
    df: pd.DataFrame, columns: list[str], fill: int | None
) -> pd.DataFrame:
    """Complete pairings and optionally fill new nulls.

    Args:
        df: Input frame.
        columns: Columns to complete.
        fill: Scalar fill for nulls, or ``None`` to leave them.

    Returns:
        A plain DataFrame.
    """
    out = complete_like(df, columns)
    if fill is None:
        return out
    return out.fillna(fill)


@pytest.mark.parametrize("fill_value", [None, 0])
def test_complete_like_preserves_subclass_metadata(fill_value: int | None) -> None:
    """A complete-style reshape keeps the subclass, metadata, and values."""
    frame = metadata_frame()
    columns = ["Year", "Taxon"]
    out = frame.complete_like_frame(columns, fill_value)
    expected = complete_like(pd.DataFrame(frame), columns)
    if fill_value is not None:
        expected = expected.fillna(fill_value)
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert out.attrs["source"] == "survey"
    assert_frame_equal(pd.DataFrame(out), expected)
    assert frame.attrs["history"] == []
    assert frame.myvar == 2


def test_complete_like_grouped_preserves_subclass_metadata() -> None:
    """A grouped complete-style method keeps the grouped frame's metadata."""

    @pf.register_dataframe_groupby_method
    def complete_like_grouped(grouped: pd.DataFrame, column: str) -> pd.DataFrame:
        """Complete ``column`` inside each group using values seen anywhere.

        Args:
            grouped: Grouped frame.
            column: Column to complete inside each group.

        Returns:
            A plain DataFrame.
        """
        frame = pd.DataFrame(grouped.obj)
        keys = grouped.keys
        group_cols = keys if isinstance(keys, list) else [keys]
        required = frame[[column]].drop_duplicates()
        pieces: list[pd.DataFrame] = []
        for _, part in frame.groupby(group_cols, sort=False):
            key_rows = part[group_cols].drop_duplicates()
            grid = required.merge(key_rows, how="cross")
            pieces.append(grid.merge(part, how="left", on=[*group_cols, column]))
        return pd.DataFrame(pd.concat(pieces, ignore_index=True))

    frame = metadata_frame()
    out = frame.groupby("Taxon").complete_like_grouped("Year")
    expected = complete_like_grouped(pd.DataFrame(frame).groupby("Taxon"), "Year")
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert_frame_equal(pd.DataFrame(out), expected)
    assert len(out) == 6
    assert frame.myvar == 2


def test_callable_spec_sees_subclass_metadata() -> None:
    """A callable argument receives the subclass, including ``_metadata``."""

    @pf.register_dataframe_method
    def from_callable(df: pd.DataFrame, spec) -> pd.DataFrame:
        """Build a one-column frame from a callable that sees ``df``.

        Args:
            df: Input frame.
            spec: Callable that receives ``df`` and returns values.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame({"k": list(spec(df))})

    frame = MetadataFrame({"k": [0]})
    frame.myvar = 2
    out = frame.from_callable(lambda item: range(item.myvar + 1))
    assert type(out) is MetadataFrame
    assert out.myvar == 2
    assert out["k"].tolist() == [0, 1, 2]


def test_instance_metadata_on_plain_frame_is_copied() -> None:
    """A ``_metadata`` list set on a plain frame is copied to the result."""

    @pf.register_dataframe_method
    def rebuild_instance_meta(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain frame tagged by the method.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        out = pd.DataFrame({"a": [1, 2]})
        out.attrs["via"] = "method"
        return out

    frame = pd.DataFrame({"a": [1]})
    frame._metadata = ["myvar"]
    frame.myvar = 4
    frame.attrs["source"] = "survey"
    out = frame.rebuild_instance_meta()
    assert type(out) is pd.DataFrame
    assert out.myvar == 4
    assert "myvar" in out._metadata
    assert out.attrs == {"via": "method"}
    assert frame.myvar == 4
    assert frame.attrs == {"source": "survey"}


def test_subclass_without_constructor_override_keeps_metadata_values() -> None:
    """Without ``_constructor``, metadata values still land on the result."""

    class BareFrame(pd.DataFrame):
        """Subclass that leaves ``_constructor`` at the pandas default."""

        _metadata = ["myvar"]

    @pf.register_dataframe_method
    def rebuild_bare(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain frame and set its own attrs.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        out = pd.DataFrame(df)
        out.attrs["via"] = "method"
        return out

    frame = BareFrame({"a": [1]})
    frame.myvar = 6
    out = frame.rebuild_bare()
    assert type(out) is pd.DataFrame
    assert out.myvar == 6
    assert out.attrs == {"via": "method"}
    assert frame.myvar == 6


def test_series_method_preserves_subclass_metadata() -> None:
    """A Series method that returns a plain Series keeps the subclass."""

    @pf.register_series_method
    def rebuild_series(series: pd.Series) -> pd.Series:
        """Return a plain Series of the same values.

        Args:
            series: Input series.

        Returns:
            A plain Series.
        """
        return pd.Series(series.to_numpy())

    series = MetadataSeries([1, 2, 3])
    series.myvar = 4
    series.attrs["source"] = "survey"
    series.attrs["history"] = []
    out = series.rebuild_series()
    assert type(out) is MetadataSeries
    assert out is not series
    assert out.myvar == 4
    assert out.attrs == {"source": "survey", "history": []}
    out.attrs["history"].append("done")
    assert series.attrs["history"] == []
    assert_series_equal(pd.Series(out), pd.Series([1, 2, 3]), check_names=False)


def test_series_method_non_pandas_result_passes_through() -> None:
    """A Series method may return a non-pandas value."""

    @pf.register_series_method
    def series_total(series: pd.Series) -> int:
        """Return the sum of the series.

        Args:
            series: Input series.

        Returns:
            The sum.
        """
        return int(series.sum())

    series = MetadataSeries([1, 2, 3])
    series.myvar = 4
    assert series.series_total() == 6
    assert series.myvar == 4


def test_series_groupby_method_preserves_metadata() -> None:
    """A SeriesGroupBy method keeps metadata from the grouped series."""

    @pf.register_series_groupby_method
    def rebuild_series_group(grouped) -> pd.Series:
        """Return a plain Series of the grouped values.

        Args:
            grouped: Grouped series.

        Returns:
            A plain Series.
        """
        return pd.Series(grouped.obj.to_numpy())

    series = MetadataSeries([1, 2, 3])
    series.myvar = 5
    out = series.groupby([0, 0, 1]).rebuild_series_group()
    assert type(out) is MetadataSeries
    assert out.myvar == 5
    assert series.myvar == 5
    assert_series_equal(pd.Series(out), pd.Series([1, 2, 3]), check_names=False)


def test_groupby_method_can_return_the_original_frame() -> None:
    """Returning the grouped frame does not copy or drop its metadata."""

    @pf.register_dataframe_groupby_method
    def return_grouped_frame(grouped) -> pd.DataFrame:
        """Return the frame being grouped.

        Args:
            grouped: Grouped frame.

        Returns:
            ``grouped.obj``.
        """
        return grouped.obj

    frame = metadata_frame()
    assert frame.groupby("Taxon").return_grouped_frame() is frame


def test_dataframe_method_copies_metadata_onto_a_series_result() -> None:
    """A Series result keeps its class and gains unset metadata."""

    @pf.register_dataframe_method
    def as_plain_series(df: pd.DataFrame) -> pd.Series:
        """Return the first column as a plain Series.

        Args:
            df: Input frame.

        Returns:
            A plain Series.
        """
        return pd.Series(df.iloc[:, 0].to_numpy())

    frame = metadata_frame()
    out = frame.as_plain_series()
    assert type(out) is pd.Series
    assert out.myvar == 2
    assert out.attrs["source"] == "survey"
    assert out.attrs is not frame.attrs
    assert frame.myvar == 2


def test_series_method_copies_metadata_onto_a_dataframe_result() -> None:
    """A DataFrame result of a Series method gains unset metadata."""

    @pf.register_series_method
    def as_plain_frame(series: pd.Series) -> pd.DataFrame:
        """Return the series values as a plain frame.

        Args:
            series: Input series.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame({"v": series.to_numpy()})

    series = MetadataSeries([1, 2])
    series.myvar = 5
    series.attrs["source"] = "survey"
    out = series.as_plain_frame()
    assert type(out) is pd.DataFrame
    assert out.myvar == 5
    assert out.attrs == {"source": "survey"}
    assert series.attrs == {"source": "survey"}
    assert series.myvar == 5


def test_intermediate_registered_call_preserves_metadata() -> None:
    """Each registered call restores metadata, including nested ones."""

    @pf.register_dataframe_method
    def inner_plain(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain copy.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    @pf.register_dataframe_method
    def outer_plain(df: pd.DataFrame) -> pd.DataFrame:
        """Call another registered method and return a plain frame.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        mid = df.inner_plain()
        assert type(mid) is MetadataFrame
        assert mid.myvar == 2
        return pd.DataFrame(mid)

    frame = metadata_frame()
    out = frame.outer_plain()
    assert type(out) is MetadataFrame
    assert out.myvar == 2


def test_tracing_path_preserves_metadata_and_reports_it() -> None:
    """The tracing callback observes the metadata-preserving result."""

    class Box:
        """Context passed around one traced call."""

        def __enter__(self) -> Box:
            """Enter the context.

            Returns:
                This context.
            """
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            """Leave the context.

            Args:
                exc_type: Exception type, if any.
                exc_value: Exception value, if any.
                traceback: Exception traceback, if any.
            """

        def handle_start_method_call(self, name, signature, args, kwargs):
            """Return the original arguments.

            Args:
                name: Method name.
                signature: Method signature.
                args: Positional arguments, including the frame.
                kwargs: Keyword arguments.

            Returns:
                The arguments and keyword arguments to use.
            """
            return args, kwargs

        def handle_end_method_call(self, ret) -> None:
            """Record the value about to be returned.

            Args:
                ret: Method result after metadata preservation.
            """
            self.seen = ret

    holder: dict[str, Box] = {}

    def factory(name, args, kwargs) -> Box:
        """Build a tracing context.

        Args:
            name: Method name.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            A new box.
        """
        del name, args, kwargs
        holder["box"] = Box()
        return holder["box"]

    pf.register.method_call_ctx_factory = factory
    try:

        @pf.register_dataframe_method
        def traced_rebuild(df: pd.DataFrame) -> pd.DataFrame:
            """Return a plain copy.

            Args:
                df: Input frame.

            Returns:
                A plain DataFrame.
            """
            return pd.DataFrame(df)

        frame = metadata_frame()
        out = frame.traced_rebuild()
        assert type(out) is MetadataFrame
        assert out.myvar == 2
        assert holder["box"].seen is out
        assert frame.myvar == 2
    finally:
        pf.register.method_call_ctx_factory = None


def test_attrs_match_ignores_comparison_errors() -> None:
    """Equal ``attrs`` match, and a comparison error counts as different."""

    class Unequal:
        """Value whose equality check always fails."""

        def __eq__(self, other: object) -> bool:
            """Reject every comparison.

            Args:
                other: Value being compared.

            Raises:
                ValueError: Always.
            """
            del other
            raise ValueError("not comparable")

    shared = {"history": []}
    assert attrs_match(shared, shared) is True
    assert attrs_match({"history": []}, {"history": []}) is True
    assert attrs_match({"v": Unequal()}, {"v": Unequal()}) is False


def test_preserve_registered_metadata_ignores_unrelated_sources() -> None:
    """Objects that are not pandas frames are returned unchanged."""
    sentinel = object()
    assert preserve_registered_metadata(sentinel, 1) == 1
    assert preserve_registered_metadata(sentinel, None) is None


def test_non_sequence_metadata_is_ignored() -> None:
    """A string ``_metadata`` is not treated as a list of names."""

    @pf.register_dataframe_method
    def rebuild_string_meta(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain frame.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = pd.DataFrame({"a": [1]})
    frame._metadata = "myvar"
    frame.myvar = 1
    out = frame.rebuild_string_meta()
    assert type(out) is pd.DataFrame
    assert out.attrs == {}
    assert "myvar" not in getattr(out, "_metadata", [])


def test_attrs_name_in_metadata_is_not_assigned_directly() -> None:
    """``attrs`` listed in ``_metadata`` stays a dict and is not shared."""

    class ListsAttrs(pd.DataFrame):
        """Subclass that names ``attrs`` inside ``_metadata``."""

        _metadata = ["attrs", "myvar"]

        @property
        def _constructor(self) -> type[ListsAttrs]:
            """Return the subclass constructor.

            Returns:
                The ``ListsAttrs`` class.
            """
            return ListsAttrs

    @pf.register_dataframe_method
    def rewrap_listed_attrs(df: pd.DataFrame) -> pd.DataFrame:
        """Construct the subclass without copying metadata.

        Args:
            df: Input frame.

        Returns:
            A new subclass instance.
        """
        return type(df)({"a": [1]})

    frame = ListsAttrs({"a": [1]})
    frame.myvar = 3
    frame.attrs["source"] = "survey"
    frame.attrs["history"] = []
    out = frame.rewrap_listed_attrs()
    assert type(out) is ListsAttrs
    assert out.myvar == 3
    assert out.attrs == {"source": "survey", "history": []}
    out.attrs["history"].append("done")
    assert frame.attrs["history"] == []


def test_same_subclass_restores_duplicate_label_flag() -> None:
    """A same-type result adopts a stricter duplicate-label flag."""

    @pf.register_dataframe_method
    def rewrap_flagged(df: pd.DataFrame) -> pd.DataFrame:
        """Construct the subclass from the cell values.

        Args:
            df: Input frame.

        Returns:
            A new subclass instance that allows duplicate labels.
        """
        return type(df)(df.to_numpy(), columns=df.columns)

    frame = metadata_frame().set_flags(allows_duplicate_labels=False)
    frame.myvar = 2
    out = frame.rewrap_flagged()
    assert type(out) is MetadataFrame
    assert out.flags.allows_duplicate_labels is False
    assert frame.flags.allows_duplicate_labels is False


def test_constructor_that_returns_the_input_does_not_replace_it() -> None:
    """A ``_constructor`` that returns the caller is not used as the result."""

    class ReturnOrigin:
        """Callable constructor that hands back the original frame."""

        def __init__(self, origin: MetadataFrame) -> None:
            self.origin = origin

        def __call__(self, result: pd.DataFrame) -> MetadataFrame:
            """Return the original frame.

            Args:
                result: Ignored.

            Returns:
                The original frame.
            """
            del result
            return self.origin

    class EchoFrame(pd.DataFrame):
        """Subclass whose ``_constructor`` returns the calling instance."""

        _metadata = ["myvar"]

        @property
        def _constructor(self) -> ReturnOrigin:
            """Return a constructor that echoes this frame.

            Returns:
                A callable that returns this frame.
            """
            return ReturnOrigin(self)

    @pf.register_dataframe_method
    def rebuild_echo(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain copy.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = EchoFrame({"a": [1]})
    frame.myvar = 8
    frame.attrs["source"] = "survey"
    out = frame.rebuild_echo()
    assert out is not frame
    assert out.myvar == 8
    assert frame.myvar == 8
    assert frame.attrs == {"source": "survey"}
    assert out.attrs == {"source": "survey"}
    assert out.attrs is not frame.attrs


def test_constructor_that_returns_a_non_frame_keeps_the_method_result() -> None:
    """A constructor that returns a non-frame does not replace the result."""

    class ReturnNumber:
        """Callable constructor that returns an integer."""

        def __call__(self, result: pd.DataFrame) -> int:
            """Return a constant.

            Args:
                result: Ignored.

            Returns:
                ``1``.
            """
            del result
            return 1

    class NumberFrame(pd.DataFrame):
        """Subclass whose ``_constructor`` does not build a frame."""

        _metadata = ["myvar"]

        @property
        def _constructor(self) -> ReturnNumber:
            """Return a constructor that yields an integer.

            Returns:
                A callable that returns ``1``.
            """
            return ReturnNumber()

    @pf.register_dataframe_method
    def rebuild_number(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain copy with its own attrs.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        out = pd.DataFrame(df)
        out.attrs["via"] = "method"
        return out

    frame = NumberFrame({"a": [1]})
    frame.myvar = 3
    out = frame.rebuild_number()
    assert type(out) is pd.DataFrame
    assert out.myvar == 3
    assert out.attrs == {"via": "method"}
    assert frame.myvar == 3


def test_finalize_that_returns_none_still_copies_metadata() -> None:
    """A ``__finalize__`` that returns ``None`` does not drop the result."""

    class FinalizeNone(pd.DataFrame):
        """Subclass whose ``__finalize__`` returns ``None``."""

        _metadata = ["myvar"]

        @property
        def _constructor(self) -> type[FinalizeNone]:
            """Return the subclass constructor.

            Returns:
                The ``FinalizeNone`` class.
            """
            return FinalizeNone

        def __finalize__(self, other, method=None, **kwargs):
            """Skip pandas finalization.

            Args:
                other: Object finalization would have copied from.
                method: Pandas method name, ignored.
                kwargs: Extra finalization arguments, ignored.

            Returns:
                ``None``.
            """
            del other, method, kwargs
            return None

    @pf.register_dataframe_method
    def rebuild_finalize_none(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain copy.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = FinalizeNone({"a": [1, 2]})
    frame.myvar = 5
    frame.attrs["source"] = "survey"
    out = frame.rebuild_finalize_none()
    assert isinstance(out, FinalizeNone)
    assert out is not frame
    assert out.myvar == 5
    assert out.attrs == {"source": "survey"}
    assert out.attrs is not frame.attrs
    assert frame.myvar == 5


def test_shared_attrs_from_finalize_are_detached() -> None:
    """``attrs`` assigned by identity in ``__finalize__`` are deep-copied."""

    class ShareAttrs(pd.DataFrame):
        """Subclass whose ``__finalize__`` reuses the input ``attrs`` dict."""

        _metadata = ["myvar"]

        @property
        def _constructor(self) -> type[ShareAttrs]:
            """Return the subclass constructor.

            Returns:
                The ``ShareAttrs`` class.
            """
            return ShareAttrs

        def __finalize__(self, other, method=None, **kwargs):
            """Assign ``other.attrs`` without copying it.

            Args:
                other: Object whose ``attrs`` should be shared.
                method: Pandas method name, ignored.
                kwargs: Extra finalization arguments, ignored.

            Returns:
                This frame.
            """
            del method, kwargs
            self.attrs = other.attrs
            self.myvar = other.myvar
            return self

    @pf.register_dataframe_method
    def rebuild_share_attrs(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain copy.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = ShareAttrs({"a": [1]})
    frame.myvar = 2
    frame.attrs["history"] = []
    out = frame.rebuild_share_attrs()
    assert type(out) is ShareAttrs
    out.attrs["history"].append("done")
    assert frame.attrs["history"] == []


def test_uncallable_constructor_keeps_the_method_result() -> None:
    """A non-callable ``_constructor`` does not break the registered method."""

    class NoConstructor(pd.DataFrame):
        """Subclass that replaces ``_constructor`` with ``None``."""

        _metadata = ["myvar"]
        _constructor = None

    @pf.register_dataframe_method
    def rebuild_no_constructor(df: pd.DataFrame) -> pd.DataFrame:
        """Return a plain copy.

        Args:
            df: Input frame.

        Returns:
            A plain DataFrame.
        """
        return pd.DataFrame(df)

    frame = NoConstructor({"a": [1]})
    frame.myvar = 7
    out = frame.rebuild_no_constructor()
    assert type(out) is pd.DataFrame
    assert out.myvar == 7
    assert frame.myvar == 7


def test_tracing_context_that_enters_as_none_still_preserves_metadata() -> None:
    """A tracing context whose enter returns ``None`` still preserves metadata."""

    class NullBox:
        """Context manager that enters as ``None``."""

        def __enter__(self) -> None:
            """Enter the context.

            Returns:
                ``None``.
            """
            return None

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            """Leave the context.

            Args:
                exc_type: Exception type, if any.
                exc_value: Exception value, if any.
                traceback: Exception traceback, if any.
            """

    def factory(name, args, kwargs) -> NullBox:
        """Build a null tracing context.

        Args:
            name: Method name.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            A context that enters as ``None``.
        """
        del name, args, kwargs
        return NullBox()

    pf.register.method_call_ctx_factory = factory
    try:

        @pf.register_dataframe_method
        def traced_null_rebuild(df: pd.DataFrame) -> pd.DataFrame:
            """Return a plain copy.

            Args:
                df: Input frame.

            Returns:
                A plain DataFrame.
            """
            return pd.DataFrame(df)

        frame = metadata_frame()
        out = frame.traced_null_rebuild()
        assert type(out) is MetadataFrame
        assert out.myvar == 2
        assert frame.myvar == 2
    finally:
        pf.register.method_call_ctx_factory = None
