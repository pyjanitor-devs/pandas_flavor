"""Tests for pandas series and dataframe method registration."""

import pandas as pd
from pandas.core.groupby.generic import DataFrameGroupBy, SeriesGroupBy

import pandas_flavor as pf


def test_register_dataframe_method():
    """Test register_dataframe_method."""

    @pf.register_dataframe_method
    def dummy_func(df: pd.DataFrame) -> pd.DataFrame:
        """Dummy function.

        Args:
            df: a pandas DataFrame

        Returns:
            df: A pandas DataFrame.
        """
        return df

    df = pd.DataFrame()
    df.dummy_func()


def test_register_series_method():
    """Test register_series_method."""

    @pf.register_series_method
    def dummy_func(s: pd.Series) -> pd.Series:
        """Dummy func.

        Args:
            s: A pandas Series.

        Returns:
            s: A pandas Series.
        """
        return s

    ser = pd.Series()
    ser.dummy_func()


def test_register_df_groupby_method():
    """Test register_dataframe_groupby_method."""

    @pf.register_dataframe_groupby_method
    def dummy_func(by: DataFrameGroupBy) -> DataFrameGroupBy:
        """Dummy func.

        Args:
            by: A DataFrameGroupBy object.

        Returns:
            DataFrameGroupBy.
        """
        return by

    df = pd.DataFrame(
        {
            "Animal": ["Falcon"],
            "Max Speed": [380.0],
        }
    )
    by = df.groupby("Animal")
    by.dummy_func()


def test_register_ser_groupby_method():
    """Test register_series_groupby_method."""

    @pf.register_series_groupby_method
    def dummy_func(by: SeriesGroupBy) -> SeriesGroupBy:
        """Dummy func.

        Args:
            by: A SeriesGroupBy object.

        Returns:
            SeriesGroupBy.
        """
        return by

    df = pd.Series(
        {
            "Animal": ["Falcon"],
        }
    )
    by = df.groupby([0])
    by.dummy_func()


def test_tracing_can_replace_dataframe_argument(monkeypatch):
    """A tracing context can pass a copy to an in-place extension method."""
    calls = []

    @pf.register_dataframe_method
    def assign_traced_column(frame, value, *, label):
        """Assign a column on the frame the extension receives."""
        frame[label] = value
        return frame

    class CopyBeforeCall:
        """Replace the receiver and rewrite the remaining call arguments."""

        def __enter__(self):
            """Return an active tracing context."""
            return self

        def __exit__(self, *exc_info):
            """Do not suppress extension exceptions."""
            return False

        def handle_start_method_call(self, name, signature, args, kwargs):
            """Return a copy as the first positional argument."""
            frame, value = args
            return (frame.copy(), value + 1), {"label": kwargs["label"] + "_copy"}

        def handle_end_method_call(self, result):
            """Record the object returned by the extension."""
            calls.append(result)

    monkeypatch.setattr(
        pf.register, "method_call_ctx_factory", lambda *_: CopyBeforeCall()
    )

    original = pd.DataFrame({"input": [1, 2]})
    result = original.assign_traced_column(10, label="output")

    pd.testing.assert_frame_equal(original, pd.DataFrame({"input": [1, 2]}))
    pd.testing.assert_frame_equal(
        result, pd.DataFrame({"input": [1, 2], "output_copy": [11, 11]})
    )
    assert calls[0] is result
