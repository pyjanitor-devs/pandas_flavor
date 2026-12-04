"""Register functions as methods of Pandas DataFrame and Series."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps

import pandas as pd
from pandas.api.extensions import (
    register_dataframe_accessor,
    register_series_accessor,
)
from pandas.core.groupby.generic import DataFrameGroupBy, SeriesGroupBy
from pandas.util._exceptions import find_stack_level

method_call_ctx_factory = None


def metadata_names(obj: object) -> list[str]:
    """Return the ``_metadata`` names declared on ``obj``.

    Args:
        obj: Object whose ``_metadata`` attribute should be read.
            The class list and a per-instance list are both accepted.

    Returns:
        Attribute names stored in ``_metadata``, excluding non-strings.
    """
    names = getattr(obj, "_metadata", ())
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        return []
    return [name for name in names if isinstance(name, str)]


def frame_for_registered_method(
    source: object,
) -> pd.DataFrame | pd.Series | None:
    """Return the DataFrame or Series a registered method was called on.

    GroupBy methods are registered on the grouper, so the frame is the
    public ``obj`` attribute. A column named ``obj`` is left untouched
    because DataFrame and Series inputs are returned directly.

    Args:
        source: Object passed to the registered function.

    Returns:
        The DataFrame or Series that carries metadata, or ``None`` when
        ``source`` has no pandas frame.
    """
    if isinstance(source, (pd.DataFrame, pd.Series)):
        return source
    grouped = getattr(source, "obj", None)
    if isinstance(grouped, (pd.DataFrame, pd.Series)):
        return grouped
    return None


def is_exact_pandas_type(obj: pd.DataFrame | pd.Series) -> bool:
    """Return whether ``obj`` is an exact DataFrame or Series.

    Args:
        obj: Pandas object to test.

    Returns:
        ``True`` when the type is ``pandas.DataFrame`` or ``pandas.Series``
        rather than a subclass.
    """
    return type(obj) is pd.DataFrame or type(obj) is pd.Series


def attribute_is_set(obj: object, name: str) -> bool:
    """Return whether ``name`` can be read from ``obj``.

    Args:
        obj: Object to inspect.
        name: Attribute name.

    Returns:
        ``False`` when reading ``name`` raises ``AttributeError``.
    """
    try:
        getattr(obj, name)
    except AttributeError:
        return False
    return True


def assign_metadata_names(
    origin: pd.DataFrame | pd.Series,
    result: pd.DataFrame | pd.Series,
) -> None:
    """Give ``result`` the ``_metadata`` names declared on ``origin``.

    Pandas ``__finalize__`` copies a name only when both objects list it.
    A per-instance list on ``origin`` is copied onto ``result`` so those
    names are included. The class list is left in place when it already
    matches.

    Args:
        origin: Object the registered method was called on.
        result: Object that should advertise the same metadata names.
    """
    origin_names = metadata_names(origin)
    result_names = metadata_names(result)
    if origin_names == result_names:
        return
    merged = list(dict.fromkeys([*result_names, *origin_names]))
    object.__setattr__(result, "_metadata", merged)


def attrs_match(origin_attrs: dict, result_attrs: dict) -> bool:
    """Return whether two ``attrs`` mappings are the same object or equal.

    Args:
        origin_attrs: Attributes from the calling object.
        result_attrs: Attributes on the method result.

    Returns:
        ``True`` when the mappings are identical or compare equal.
        Comparison errors count as not equal.
    """
    if origin_attrs is result_attrs:
        return True
    try:
        compared = result_attrs == origin_attrs
    except (ValueError, TypeError):
        return False
    return compared is True


@contextmanager
def blank_attrs(obj: pd.DataFrame | pd.Series) -> Iterator[dict | None]:
    """Hide ``attrs`` for one pandas call, then put the mapping back.

    ``copy`` and the default ``__finalize__`` deep-copy a non-empty
    ``attrs`` dict. Hiding it keeps that copy from running so this wrapper
    can deep-copy the mapping once. The previous mapping is restored on
    the way out, including when the call raises.

    Args:
        obj: Frame whose ``attrs`` should be hidden.

    Yields:
        The mapping that was on ``obj``.
    """
    saved = getattr(obj, "attrs", None)
    obj.attrs = {}
    try:
        yield saved if isinstance(saved, dict) else None
    finally:
        if isinstance(saved, dict):
            obj.attrs = saved


def containers_share(left: object, right: object) -> bool:
    """Return whether ``left`` and ``right`` share a dict or list.

    Args:
        left: Value from one ``attrs`` mapping.
        right: Value from another ``attrs`` mapping.

    Returns:
        ``True`` when a dict or list in ``left`` is the same object as
        one reachable from ``right``.
    """
    if not isinstance(left, (dict, list)):
        return False
    if left is right:
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        for key, value in left.items():
            if key in right and containers_share(value, right[key]):
                return True
        return False
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return any(
            containers_share(item, other)
            for item, other in zip(left, right)
            if isinstance(item, (dict, list))
        )
    return False


def merged_mapping(origin: pd.DataFrame | pd.Series, method_attrs: dict) -> dict:
    """Merge caller ``attrs`` with keys the method set.

    The method's keys replace the caller's keys. The result is a new dict
    whose nested values still alias the inputs until they are deep-copied.

    Args:
        origin: Object the registered method was called on.
        method_attrs: ``attrs`` from the object the method returned.

    Returns:
        A shallow merge with ``method_attrs`` winning.
    """
    origin_attrs = getattr(origin, "attrs", None)
    merged = dict(origin_attrs) if isinstance(origin_attrs, dict) else {}
    merged.update(method_attrs)
    return merged


def assign_isolated_attrs(
    target: pd.DataFrame | pd.Series,
    desired: dict,
    sources: tuple[dict, ...],
) -> None:
    """Give ``target`` one deep copy of ``desired`` when it needs one.

    A mapping that already matches ``desired`` and shares no dict or list
    with ``sources`` is left in place. Every other case is one
    ``deepcopy``.

    Args:
        target: Frame that should carry ``desired``.
        desired: ``attrs`` to store. Nested values may alias ``sources``.
        sources: Mappings ``target.attrs`` must not share structure with.
    """
    current = getattr(target, "attrs", None)
    if isinstance(current, dict) and attrs_match(current, desired):
        shares = any(containers_share(current, source) for source in sources)
        if not shares:
            return
    target.attrs = deepcopy(desired)


def copy_strict_flag(
    origin: pd.DataFrame | pd.Series,
    filled: pd.DataFrame | pd.Series,
) -> None:
    """Copy a ban on duplicate labels from ``origin`` onto ``filled``.

    Args:
        origin: Object the registered method was called on.
        filled: Frame that should follow ``origin``'s flag.
    """
    if (
        hasattr(origin, "flags")
        and hasattr(filled, "flags")
        and not origin.flags.allows_duplicate_labels
        and filled.flags.allows_duplicate_labels
    ):
        filled.flags.allows_duplicate_labels = False


def finalizer_is_pandas_default(obj: pd.DataFrame | pd.Series) -> bool:
    """Return whether ``obj`` uses pandas' own ``__finalize__``.

    Args:
        obj: Frame whose finalizer should be checked.

    Returns:
        ``True`` when the class did not replace ``__finalize__``.
    """
    finalizer = type(obj).__finalize__
    return finalizer is pd.DataFrame.__finalize__ or finalizer is pd.Series.__finalize__


def call_finalizer(
    rebuilt: pd.DataFrame | pd.Series,
    origin: pd.DataFrame | pd.Series,
) -> object:
    """Run ``__finalize__`` and leave ``attrs`` for one later deep copy.

    The pandas default finalizer deep-copies non-empty ``attrs``. Those
    are hidden for that call. A finalizer the class replaced sees the
    real mapping. ``origin.attrs`` is restored before this returns,
    including when the finalizer raises.

    Args:
        rebuilt: New frame produced by the subclass constructor.
        origin: Object the registered method was called on.

    Returns:
        Whatever ``__finalize__`` returns.
    """
    if finalizer_is_pandas_default(rebuilt):
        with blank_attrs(origin):
            return rebuilt.__finalize__(origin)
    return rebuilt.__finalize__(origin)


def frame_already_carries(
    origin: pd.DataFrame | pd.Series,
    result: pd.DataFrame | pd.Series,
    *,
    copy_attrs: bool,
) -> bool:
    """Return whether ``result`` already has the metadata we would write.

    Args:
        origin: Object the registered method was called on.
        result: DataFrame or Series returned by the method.
        copy_attrs: When ``True``, also require detached non-empty
            ``attrs`` and the caller's duplicate-label flag.

    Returns:
        ``True`` when writing metadata would not change ``result``.
    """
    if metadata_names(origin) != metadata_names(result):
        return False
    for name in metadata_names(origin):
        if name == "attrs":
            continue
        if not attribute_is_set(origin, name):
            continue
        origin_value = getattr(origin, name)
        if not attribute_is_set(result, name):
            return False
        if getattr(result, name) is None and origin_value is not None:
            return False
    if not copy_attrs:
        return True
    origin_attrs = getattr(origin, "attrs", None)
    current_attrs = getattr(result, "attrs", None)
    if isinstance(origin_attrs, dict) and isinstance(current_attrs, dict):
        shared = current_attrs is origin_attrs or containers_share(
            current_attrs, origin_attrs
        )
        if shared or (origin_attrs and not current_attrs):
            return False
    elif origin_attrs:
        return False
    return not (
        hasattr(origin, "flags")
        and hasattr(result, "flags")
        and not origin.flags.allows_duplicate_labels
        and result.flags.allows_duplicate_labels
    )


def rebuild_with_constructor(
    origin: pd.DataFrame | pd.Series,
    result: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series | None:
    """Rebuild ``result`` with ``origin._constructor`` and finalize it.

    Subclasses that follow the pandas ``_constructor`` convention get their
    type back. A plain DataFrame or Series of the same kind is included,
    whether the method built it or received it as an argument. The
    constructor's return value is ignored when it is not a new DataFrame
    or Series. Constructor and finalizer errors propagate to the caller.
    ``attrs`` are deep-copied once: keys the method set win, and the
    caller's mapping is not shared with the result.

    Args:
        origin: Subclass instance the method was called on.
        result: DataFrame or Series returned by the method.

    Returns:
        The rebuilt object, or ``None`` when the constructor does not
        produce a new DataFrame or Series.
    """
    constructor = origin._constructor
    if not callable(constructor):
        return None
    raw_attrs = getattr(result, "attrs", None)
    method_attrs = dict(raw_attrs) if isinstance(raw_attrs, dict) else {}
    with blank_attrs(result):
        rebuilt = constructor(result)
    if rebuilt is origin or not isinstance(rebuilt, (pd.DataFrame, pd.Series)):
        return None
    # A subclass that does not override ``_constructor`` gets a plain
    # DataFrame or Series back. Keep the method's object in that case so
    # its attrs and flags are not discarded, and copy metadata onto it.
    if is_exact_pandas_type(rebuilt) and type(rebuilt) is type(result):
        return None
    assign_metadata_names(origin, rebuilt)
    finalized = call_finalizer(rebuilt, origin)
    if not isinstance(finalized, (pd.DataFrame, pd.Series)) or finalized is origin:
        # ``__finalize__`` did not return the new object. Fill metadata on
        # ``rebuilt`` so the caller does not receive ``origin`` or ``None``.
        return copy_unset_metadata(
            origin,
            rebuilt,
            copy_attrs=True,
            owned=True,
            method_attrs=method_attrs,
            merge_method_attrs=True,
        )
    assign_isolated_attrs(
        finalized,
        merged_mapping(origin, method_attrs),
        tuple(
            mapping
            for mapping in (getattr(origin, "attrs", None), method_attrs)
            if isinstance(mapping, dict)
        ),
    )
    copy_strict_flag(origin, finalized)
    return finalized


def copy_for_metadata(
    result: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series:
    """Return a shallow copy that can take metadata without changing ``result``.

    The default ``copy`` hides ``attrs`` first so pandas does not deep-copy
    them. The copy then points at the saved mapping, and the caller
    deep-copies once if that mapping must be detached. A copy that raises
    propagates. A copy that comes back as ``result`` itself is an error.

    Args:
        result: DataFrame or Series returned by the method.

    Returns:
        A distinct DataFrame or Series.

    Raises:
        RuntimeError: The copy is ``result`` or not a DataFrame or Series.
    """
    default_copy = (
        type(result).copy is pd.DataFrame.copy or type(result).copy is pd.Series.copy
    )
    saved: dict | None = None
    if default_copy:
        with blank_attrs(result) as saved:
            copied = result.copy(deep=False)
    else:
        copied = result.copy(deep=False)
    if copied is result or not isinstance(copied, (pd.DataFrame, pd.Series)):
        raise RuntimeError("Could not copy the method result to attach metadata.")
    # Pandas ``__finalize__`` writes ``None`` for every listed name. Drop
    # names the method's object never had so a copy does not invent them.
    for name in metadata_names(copied):
        if name == "attrs" or attribute_is_set(result, name):
            continue
        if name not in copied.__dict__ or copied.__dict__[name] is not None:
            continue
        object.__delattr__(copied, name)
    if default_copy and isinstance(saved, dict):
        copied.attrs = saved
    return copied


def copy_unset_metadata(
    origin: pd.DataFrame | pd.Series,
    result: pd.DataFrame | pd.Series,
    *,
    copy_attrs: bool,
    owned: bool = False,
    method_attrs: dict | None = None,
    merge_method_attrs: bool = False,
) -> pd.DataFrame | pd.Series:
    """Copy metadata ``origin`` has and ``result`` does not.

    The writes land on a shallow copy of ``result``, unless ``owned`` is
    true and ``result`` was just built here. The object the method
    returned is not modified, so an argument or a cached frame handed back
    by the method stays as it was. A result that already carries the
    metadata is returned as it is, which keeps a second ``attrs`` copy
    off the subclass path. Values the method already set are left alone,
    except a ``None`` that pandas uses when an intermediate frame did not
    have the attribute. That ``None`` is replaced when the caller has a
    value. ``attrs`` are deep-copied at most once. Other ``_metadata``
    values are assigned by reference, matching pandas ``__finalize__``.
    A failure to copy ``result`` raises.

    Args:
        origin: Object the registered method was called on.
        result: DataFrame or Series returned by the method.
        copy_attrs: When ``True``, also fill empty ``attrs`` and a
            permissive duplicate-label flag from ``origin``.
        owned: When ``True``, ``result`` was just built by this wrapper
            and is updated in place.
        method_attrs: ``attrs`` captured from the method result. Used
            when ``merge_method_attrs`` is true.
        merge_method_attrs: When ``True``, store the caller ``attrs``
            with ``method_attrs`` winning, instead of keeping a non-empty
            mapping already on ``result``.

    Returns:
        ``result`` when it already carries the metadata, otherwise a copy
        with the missing metadata filled in.
    """
    if (
        not owned
        and not merge_method_attrs
        and frame_already_carries(origin, result, copy_attrs=copy_attrs)
    ):
        return result
    filled = result if owned else copy_for_metadata(result)
    assign_metadata_names(origin, filled)
    for name in metadata_names(origin):
        if name == "attrs":
            continue
        if not attribute_is_set(origin, name):
            continue
        origin_value = getattr(origin, name)
        if attribute_is_set(filled, name):
            # Pandas writes ``None`` when an intermediate frame did not have
            # the attribute. Treat that as missing when the caller has a value.
            if getattr(filled, name) is None and origin_value is not None:
                object.__setattr__(filled, name, origin_value)
            continue
        object.__setattr__(filled, name, origin_value)
    if not copy_attrs:
        return filled
    origin_attrs = getattr(origin, "attrs", None)
    if merge_method_attrs:
        desired = merged_mapping(origin, method_attrs or {})
        sources = tuple(
            mapping
            for mapping in (origin_attrs, method_attrs)
            if isinstance(mapping, dict)
        )
    else:
        current = getattr(filled, "attrs", None)
        if isinstance(current, dict) and current and current is not origin_attrs:
            desired = current
        else:
            desired = origin_attrs if isinstance(origin_attrs, dict) else {}
        original_attrs = getattr(result, "attrs", None)
        sources = tuple(
            mapping
            for mapping in (origin_attrs, original_attrs)
            if isinstance(mapping, dict)
        )
    assign_isolated_attrs(filled, desired, sources)
    copy_strict_flag(origin, filled)
    return filled


def metadata_should_propagate(origin: pd.DataFrame | pd.Series) -> bool:
    """Return whether ``origin`` has metadata worth copying.

    Exact DataFrame and Series instances keep the ``attrs`` their method
    produced. They still propagate a ``_metadata`` list set on the
    instance itself. Subclasses always propagate.

    Args:
        origin: Object the registered method was called on.

    Returns:
        ``True`` when metadata should be copied onto the result.
    """
    if not is_exact_pandas_type(origin):
        return True
    return metadata_names(origin) != metadata_names(type(origin))


def preserve_registered_metadata(source: object, result: object) -> object:
    """Preserve pandas metadata on a registered method's return value.

    When ``source`` is a DataFrame or Series subclass (or a GroupBy of
    one) and ``result`` is a DataFrame or Series of the same kind whose
    type dropped that subclass, the result is rebuilt with
    ``_constructor`` and ``__finalize__``. A plain frame passed in as an
    argument is rebuilt the same way. That restores the subclass, the
    attributes named in ``_metadata``, and one deep copy of ``attrs``.

    The same attributes are filled in when the result is already the
    subclass but the method did not set them. That fill is applied to a
    copy, so another frame the method returned is not modified. A result
    that already carries them is returned as the method produced it. A
    DataFrame result from a Series method, and a Series result from a
    DataFrame method, keep the class the method returned and receive any
    metadata they do not already have.

    ``None``, non-pandas results, and the input object itself are
    returned unchanged. Exact ``DataFrame`` and ``Series`` inputs keep
    the ``attrs`` the method produced. When rebuilding drops those
    ``attrs``, the method's keys are put back and win over the caller's
    keys. The caller's ``attrs`` are not shared with the result. A
    constructor, finalizer, or copy error propagates. ``source`` is not
    mutated.

    Args:
        source: Object the registered method was called on.
        result: Value returned by the method.

    Returns:
        ``result``, or a metadata-preserving DataFrame or Series built
        from it.
    """
    if result is None or result is source:
        return result

    origin = frame_for_registered_method(source)
    if origin is None or result is origin:
        return result
    if not isinstance(result, (pd.DataFrame, pd.Series)):
        return result

    same_kind = isinstance(origin, pd.DataFrame) is isinstance(result, pd.DataFrame)
    origin_type = type(origin)
    result_type = type(result)
    if (
        same_kind
        and origin_type is not result_type
        and issubclass(origin_type, result_type)
    ):
        rebuilt = rebuild_with_constructor(origin, result)
        if rebuilt is not None:
            return rebuilt

    if not metadata_should_propagate(origin):
        return result
    return copy_unset_metadata(
        origin,
        result,
        copy_attrs=not is_exact_pandas_type(origin),
    )


def call_registered_method(
    method,
    method_signature: inspect.Signature,
    pandas_obj: object,
    args: tuple,
    kwargs: dict,
) -> object:
    """Call a registered method and preserve metadata on its result.

    Args:
        method: Callable registered as a pandas method.
        method_signature: Signature of ``method``.
        pandas_obj: Object the method was called on.
        args: Positional arguments supplied by the caller.
        kwargs: Keyword arguments supplied by the caller.

    Returns:
        The method result, with metadata preserved when that result is a
        DataFrame or Series.
    """
    global method_call_ctx_factory
    if method_call_ctx_factory is None:
        result = method(pandas_obj, *args, **kwargs)
        return preserve_registered_metadata(pandas_obj, result)
    return handle_pandas_extension_call(
        method, method_signature, pandas_obj, args, kwargs
    )


def handle_pandas_extension_call(method, method_signature, obj, args, kwargs):
    """Handle pandas extension call.

    This function is called when the user calls
    a pandas DataFrame object's method.
    The pandas extension mechanism passes args and kwargs
    of the original method call as it is applied to obj.

    Our implementation uses the global variable `method_call_ctx_factory`.

    `method_call_ctx_factory` can be either None or an abstract class.

    When `method_call_ctx_factory` is None,
    the implementation calls the registered method
    with unmodified args and kwargs and returns underlying method result.

    When `method_call_ctx_factory` is not None,
    `method_call_ctx_factory` is expected to refer to
    the function to create the context object.
    The context object will be used to process
    inputs and outputs of `method` calls.
    It is also possible that
    the context object method `handle_start_method_call`
    will modify original args and kwargs before `method` call.

    `method_call_ctx_factory` is a function
    that should have the following signature:

     `f(method_name: str, args: list, kwargs: dict) -> MethodCallCtx`


    MethodCallCtx is an abstract class:
    class MethodCallCtx(abc.ABC):

        @abstractmethod
        def __enter__(self) -> None:
            raise NotImplemented

        @abstractmethod
        def __exit__(self, exc_type, exc_value, traceback) -> None:
            raise NotImplemented

        @abstractmethod
        def handle_start_method_call(self, method_name: str, method_signature: inspect.Signature, method_args: list, method_kwargs: dict) -> tuple(list, dict):
            raise NotImplemented

        @abstractmethod
        def handle_end_method_call(self, ret: object) -> None:
            raise NotImplemented


    Args:
        method (callable): method object as registered by decorator
            register_dataframe_method (or register_series_method)
        method_signature: signature of method as returned by inspect.signature
        obj: Dataframe or Series
        args: The arguments to pass to the registered method.
        kwargs: The keyword arguments to pass to the registered method.

    Returns:
        The method result. DataFrame and Series results keep metadata
        from the object the method was called on.
        ``handle_end_method_call`` receives that same object, after
        metadata preservation. Preservation runs inside the tracing
        context, so an error there, including from a subclass
        constructor, ``__finalize__``, or the metadata copy, is also
        passed to ``__exit__``.
    """  # noqa: E501

    global method_call_ctx_factory
    with method_call_ctx_factory(method.__name__, args, kwargs) as method_call_ctx:
        if method_call_ctx is None:  # nullcontext __enter__ returns None
            ret = method(obj, *args, **kwargs)
        else:
            all_args = tuple([obj] + list(args))
            (
                new_args,
                new_kwargs,
            ) = method_call_ctx.handle_start_method_call(
                method.__name__, method_signature, all_args, kwargs
            )
            args = new_args[1:]
            kwargs = new_kwargs

            ret = method(obj, *args, **kwargs)

        ret = preserve_registered_metadata(obj, ret)
        if method_call_ctx is not None:
            method_call_ctx.handle_end_method_call(ret)

        return ret


def register_dataframe_method(method):
    """Register a function as a method attached to the Pandas DataFrame.

    Example:

        @register_dataframe_method
        def print_column(df, col):
            '''Print the dataframe column given'''
            print(df[col])

    Args:
        method (callable): callable to register as a dataframe method.

    Returns:
        callable: The original method.
    """

    method_signature = inspect.signature(method)

    def inner(*args, **kwargs):
        """Inner function to register the method.

        This function is called when the user
        decorates a function with register_dataframe_method.

        Args:
            *args: The arguments to pass to the registered method.
            **kwargs: The keyword arguments to pass to the registered method.

        Returns:
            method: The original method.
        """

        class AccessorMethod(object):
            """DataFrame Accessor method class.

            Args:
                pandas_obj (pandas.DataFrame): The pandas DataFrame object.
            """

            def __init__(self, pandas_obj):
                self._obj = pandas_obj

            @wraps(method)
            def __call__(self, *args, **kwargs):
                """Call the accessor method.

                Args:
                    *args: The arguments to pass to the registered method.
                    **kwargs: The keyword arguments to pass
                        to the registered method.

                Returns:
                    object: The result of calling of the method.
                """
                return call_registered_method(
                    method, method_signature, self._obj, args, kwargs
                )

        register_dataframe_accessor(method.__name__)(AccessorMethod)

        return method

    return inner()


def register_series_method(method):
    """Register a function as a method attached to the Pandas Series.

    Args:
        method (callable): callable to register as a series method.

    Returns:
        callable: The original method.
    """

    method_signature = inspect.signature(method)

    def inner(*args, **kwargs):
        """Inner function to register the method.

        Args:
            *args: The arguments to pass to the registered method.
            **kwargs: The keyword arguments to pass to the registered method.

        Returns:
            method: The original method.
        """

        class AccessorMethod(object):
            """Series Accessor method class.

            Args:
                pandas_obj (pandas.Series): The pandas Series object.
            """

            __doc__ = method.__doc__

            def __init__(self, pandas_obj):
                self._obj = pandas_obj

            @wraps(method)
            def __call__(self, *args, **kwargs):
                """Call the accessor method.

                Args:
                    *args: The arguments to pass to the registered method.
                    **kwargs: The keyword arguments to pass
                        to the registered method.

                Returns:
                    object: The result of calling of the method.
                """
                return call_registered_method(
                    method, method_signature, self._obj, args, kwargs
                )

        register_series_accessor(method.__name__)(AccessorMethod)

        return method

    return inner()


# variant of pandas' accessor

# copied from pandas' accessor file - pandas/pandas/core/accessor.py
"""

accessor.py contains base classes for implementing accessor properties
that can be mixed into or pinned onto other pandas classes.

"""


class CachedAccessor:
    """
    Custom property-like object.

    A descriptor for caching accessors.

    Parameters
    ----------
    name : str
        Namespace that will be accessed under, e.g. ``df.foo``.
    accessor : DataFrameGroupBy
        Class with the extension methods.

    Notes
    -----
    For accessor, The class's __init__ method assumes that one of
    ``Series``, ``DataFrame`` or ``Index`` as the
    single argument ``data``.
    """

    def __init__(self, name: str, accessor: DataFrameGroupBy) -> None:
        self._name = name
        self._accessor = accessor

    def __get__(self, obj, cls):
        """Get the accessor object.

        Args:
            obj: The object instance.
            cls: The class.

        Returns:
            The accessor object.
        """
        if obj is None:
            # we're accessing the attribute of the class, i.e., Dataset.geo
            return self._accessor
        accessor_obj = self._accessor(obj)
        # Replace the property with the accessor object. Inspired by:
        # https://www.pydanny.com/cached-property.html
        # We need to use object.__setattr__ because we overwrite __setattr__ on
        # NDFrame
        object.__setattr__(obj, self._name, accessor_obj)
        return accessor_obj


def _register_accessor(name: str, cls: DataFrameGroupBy | SeriesGroupBy):
    """
    Register a custom accessor on a pandas GroupBy object.

    Args:
        name : str
            Name under which the accessor should be registered.
            A warning is issued
            if this name conflicts with a preexisting attribute.
        cls: DataFrameGroupBy|SeriesGroupBy

    Returns:
        A class decorator.
    """

    def decorator(accessor):
        """Register the accessor on the class.

        Args:
            accessor: The accessor class to register.

        Returns:
            The accessor class.
        """
        if hasattr(cls, name):
            warnings.warn(
                f"registration of accessor {repr(accessor)} under name "
                f"{repr(name)} for type {repr(cls)} "
                "is overriding a preexisting "
                f"attribute with the same name.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
        setattr(cls, name, CachedAccessor(name, accessor))
        if not hasattr(cls, "_accessors"):
            cls._accessors = set()
        cls._accessors.add(name)
        return accessor

    return decorator


def register_dataframe_groupby_accessor(name: str):
    """Register a custom accessor on a pandas DataFrameGroupBy object.

    Args:
        name: Name under which the accessor should be registered.

    Returns:
        A class decorator.
    """
    return _register_accessor(name, DataFrameGroupBy)


def register_series_groupby_accessor(name: str):
    """Register a custom accessor on a pandas SeriesGroupBy object.

    Args:
        name: Name under which the accessor should be registered.

    Returns:
        A class decorator.
    """
    return _register_accessor(name, SeriesGroupBy)


def register_dataframe_groupby_method(method):
    """Register a function as a method attached to the pandas DataFrameGroupBy.

    Example:
        >>> @register_dataframe_groupby_method # doctest: +SKIP
        >>> def print_column(grp, col): # doctest: +SKIP
        ...    '''Print the dataframe column given''' # doctest: +SKIP
        ...    print(grp[col]) # doctest: +SKIP

    !!! info "New in version 0.8.0"

    Args:
        method: Function to be registered as a method
            on the DataFrameGroupBy object.

    Returns:
        callable: The original method.
    """
    method_signature = inspect.signature(method)

    def inner(*args: tuple, **kwargs: dict):
        """Inner function to register the method.

        This function is called when the user
        decorates a function with register_dataframe_groupby_method.

        Args:
            *args: The arguments to pass to the registered method.
            **kwargs: The keyword arguments to pass to the registered method.

        Returns:
            method: The original method.
        """

        class AccessorMethod(object):
            """DataFrameGroupBy Accessor method class.

            Args:
                obj: The pandas DataFrameGroupBy object.
            """

            __doc__ = method.__doc__

            def __init__(self, obj):
                self._obj = obj

            @wraps(method)
            def __call__(self, *args, **kwargs):
                """Call the accessor method.

                Args:
                    *args: The arguments to pass to the registered method.
                    **kwargs: The keyword arguments to pass
                        to the registered method.

                Returns:
                    object: The result of calling of the method.
                """
                return call_registered_method(
                    method, method_signature, self._obj, args, kwargs
                )

        register_dataframe_groupby_accessor(method.__name__)(AccessorMethod)
        return method

    return inner()


def register_series_groupby_method(method):
    """Register a function as a method attached to the pandas SeriesGroupBy.

    Example:
        >>> @register_series_groupby_method # doctest: +SKIP
        >>> def print_column(grp, col): # doctest: +SKIP
        ...    '''Print the dataframe column given''' # doctest: +SKIP
        ...    print(grp[col]) # doctest: +SKIP

    !!! info "New in version 0.8.0"

    Args:
        method: Function to be registered as a method
            on the SeriesGroupBy object.

    Returns:
        callable: The original method.
    """
    method_signature = inspect.signature(method)

    def inner(*args: tuple, **kwargs: dict):
        """Inner function to register the method.

        This function is called when the user
        decorates a function with register_series_groupby_method.

        Args:
            *args: The arguments to pass to the registered method.
            **kwargs: The keyword arguments to pass to the registered method.

        Returns:
            method: The original method.
        """

        class AccessorMethod(object):
            """SeriesGroupBy Accessor method class.

            Args:
                obj: The pandas SeriesGroupBy object.
            """

            __doc__ = method.__doc__

            def __init__(self, obj):
                self._obj = obj

            @wraps(method)
            def __call__(self, *args, **kwargs):
                """Call the accessor method.

                Args:
                    *args: The arguments to pass to the registered method.
                    **kwargs: The keyword arguments to pass
                        to the registered method.

                Returns:
                    object: The result of calling of the method.
                """
                return call_registered_method(
                    method, method_signature, self._obj, args, kwargs
                )

        register_series_groupby_accessor(method.__name__)(AccessorMethod)
        return method

    return inner()
