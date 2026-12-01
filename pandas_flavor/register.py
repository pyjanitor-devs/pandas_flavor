"""Register functions as methods of Pandas DataFrame and Series."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Sequence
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
# Returned by ``rebuild_with_constructor`` when the subclass constructor or
# finalizer fails. The method's own result is then returned unchanged.
keep_method_result = object()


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


def detach_shared_attrs(
    origin: pd.DataFrame | pd.Series,
    result: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series:
    """Deep-copy ``attrs`` when ``result`` still shares ``origin``'s dict.

    Pandas ``__finalize__`` already deep-copies ``attrs``. This guards
    older pandas versions that assigned the same dictionary, so later
    edits to the result do not change the input.

    Args:
        origin: Object the attributes were copied from.
        result: Object that received the copy.

    Returns:
        ``result``.
    """
    origin_attrs = getattr(origin, "attrs", None)
    result_attrs = getattr(result, "attrs", None)
    # ``__finalize__`` may reuse the dict or shallow-copy it, which still
    # shares nested values such as lists. Replace a matching mapping with
    # a deep copy so later edits do not change the input.
    if (
        isinstance(origin_attrs, dict)
        and origin_attrs
        and isinstance(result_attrs, dict)
        and attrs_match(origin_attrs, result_attrs)
    ):
        result.attrs = deepcopy(origin_attrs)
    return result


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


def overlay_method_attrs(
    origin: pd.DataFrame | pd.Series,
    rebuilt: pd.DataFrame | pd.Series,
    method_attrs: dict,
) -> pd.DataFrame | pd.Series:
    """Keep ``attrs`` the method set, then fill any keys it left out.

    ``origin`` is only read. The mapping assigned to ``rebuilt`` is a new
    dict, and nested values taken from the method are copied.

    Args:
        origin: Object the registered method was called on.
        rebuilt: New DataFrame or Series created from the method result.
        method_attrs: ``attrs`` from the object the method returned.
            An empty mapping leaves ``rebuilt`` unchanged aside from
            detaching a shared dict.

    Returns:
        ``rebuilt``.
    """
    rebuilt = detach_shared_attrs(origin, rebuilt)
    if not method_attrs:
        return rebuilt
    current = getattr(rebuilt, "attrs", None)
    merged = deepcopy(current) if isinstance(current, dict) else {}
    for key, value in method_attrs.items():
        merged[key] = deepcopy(value)
    rebuilt.attrs = merged
    return rebuilt


def finalize_rebuilt(
    origin: pd.DataFrame | pd.Series,
    rebuilt: pd.DataFrame | pd.Series,
    method_attrs: dict,
) -> pd.DataFrame | pd.Series:
    """Propagate metadata from ``origin`` onto a newly built pandas object.

    ``origin`` is only read. Keys present in ``method_attrs`` win over the
    caller's ``attrs``. The mapping on the result is not shared with either.

    Args:
        origin: Object the registered method was called on.
        rebuilt: New DataFrame or Series created from the method result.
        method_attrs: ``attrs`` from the object the method returned.

    Returns:
        ``rebuilt`` after ``__finalize__``.
    """
    assign_metadata_names(origin, rebuilt)
    finalized = rebuilt.__finalize__(origin)
    if not isinstance(finalized, (pd.DataFrame, pd.Series)) or finalized is origin:
        # ``__finalize__`` did not return the new object. Fill metadata on
        # ``rebuilt`` so the caller does not receive ``origin`` or ``None``.
        filled = copy_unset_metadata(
            origin,
            rebuilt,
            copy_attrs=not is_exact_pandas_type(origin),
            owned=True,
        )
        return overlay_method_attrs(origin, filled, method_attrs)
    return overlay_method_attrs(origin, finalized, method_attrs)


def rebuild_with_constructor(
    origin: pd.DataFrame | pd.Series,
    result: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series | None:
    """Rebuild ``result`` with ``origin._constructor`` and finalize it.

    Subclasses that follow the pandas ``_constructor`` convention get their
    type back. The constructor's return value is used as-is when it is not
    a DataFrame or Series, and the caller keeps the original result. If the
    constructor or finalizer raises, ``keep_method_result`` is returned so
    the method's object can be passed through unchanged.

    Args:
        origin: Subclass instance the method was called on.
        result: DataFrame or Series returned by the method.

    Returns:
        The rebuilt object, ``None`` when the constructor does not produce
        a new DataFrame or Series, or ``keep_method_result`` when building
        that object fails.
    """
    constructor = origin._constructor
    if not callable(constructor):
        return None
    raw_attrs = getattr(result, "attrs", None)
    method_attrs = deepcopy(raw_attrs) if isinstance(raw_attrs, dict) else {}
    try:
        rebuilt = constructor(result)
    except Exception:
        return keep_method_result
    if rebuilt is origin or not isinstance(rebuilt, (pd.DataFrame, pd.Series)):
        return None
    # A subclass that does not override ``_constructor`` gets a plain
    # DataFrame or Series back. Keep the method's object in that case so
    # its attrs and flags are not discarded, and copy metadata onto it.
    if is_exact_pandas_type(rebuilt) and type(rebuilt) is type(result):
        return None
    try:
        return finalize_rebuilt(origin, rebuilt, method_attrs)
    except Exception:
        return keep_method_result


def copy_for_metadata(
    result: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series | None:
    """Return a shallow copy that can take metadata without changing ``result``.

    Pandas' copy already gives the new object its own ``attrs`` dict. When
    it does not, the shared dict is deep-copied here. A copy that fails or
    comes back as ``result`` itself is reported as ``None`` so the caller
    can leave the method's object alone.

    Args:
        result: DataFrame or Series returned by the method.

    Returns:
        A distinct DataFrame or Series, or ``None`` when one cannot be made.
    """
    try:
        copied = result.copy(deep=False)
    except Exception:
        return None
    if copied is result or not isinstance(copied, (pd.DataFrame, pd.Series)):
        return None
    # Pandas ``__finalize__`` writes ``None`` for every listed name. Drop
    # names the method's object never had so a copy does not invent them.
    for name in metadata_names(copied):
        if name == "attrs" or attribute_is_set(result, name):
            continue
        if name not in copied.__dict__ or copied.__dict__[name] is not None:
            continue
        object.__delattr__(copied, name)
    copied_attrs = getattr(copied, "attrs", None)
    source_attrs = getattr(result, "attrs", None)
    # ``copy`` may reuse the dict or shallow-copy it, which still shares
    # nested values such as lists. Replace a matching mapping.
    if (
        isinstance(copied_attrs, dict)
        and isinstance(source_attrs, dict)
        and attrs_match(source_attrs, copied_attrs)
    ):
        copied.attrs = deepcopy(source_attrs)
    return copied


def copy_unset_metadata(
    origin: pd.DataFrame | pd.Series,
    result: pd.DataFrame | pd.Series,
    *,
    copy_attrs: bool,
    owned: bool = False,
) -> pd.DataFrame | pd.Series:
    """Copy metadata ``origin`` has and ``result`` does not.

    The writes land on a shallow copy of ``result``. The object the method
    returned is not modified, so an argument or a cached frame handed back
    by the method stays as it was. Values the method already set are left
    alone, except a ``None`` that pandas uses when an intermediate frame
    did not have the attribute. That ``None`` is replaced when the caller
    has a value. ``attrs`` are copied only when ``copy_attrs`` is true and
    the copy's ``attrs`` are empty or still the caller's dictionary, and
    the copy is deep so the input dictionary is not shared. Other
    ``_metadata`` values are assigned by reference, matching pandas
    ``__finalize__``.

    Args:
        origin: Object the registered method was called on.
        result: DataFrame or Series returned by the method.
        copy_attrs: When ``True``, also fill empty ``attrs`` and a
            permissive duplicate-label flag from ``origin``.
        owned: When ``True``, ``result`` was just built by this wrapper
            and may be updated in place if it cannot be copied.

    Returns:
        A copy of ``result`` with missing metadata filled in, or
        ``result`` itself when it cannot be copied.
    """
    filled = copy_for_metadata(result)
    if filled is None:
        if not owned:
            return result
        filled = result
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
    result_attrs = getattr(filled, "attrs", None)
    shared_or_empty = result_attrs is origin_attrs or not result_attrs
    if (
        isinstance(origin_attrs, dict)
        and origin_attrs
        and isinstance(result_attrs, dict)
        and shared_or_empty
    ):
        filled.attrs = deepcopy(origin_attrs)
    if (
        hasattr(origin, "flags")
        and hasattr(filled, "flags")
        and not origin.flags.allows_duplicate_labels
        and filled.flags.allows_duplicate_labels
    ):
        filled.flags.allows_duplicate_labels = False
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
    ``_constructor`` and ``__finalize__``. That restores the subclass,
    the attributes named in ``_metadata``, and a deep copy of ``attrs``.

    The same attributes are filled in when the result is already the
    subclass but the method did not set them. That fill is applied to a
    copy, so another frame the method returned is not modified. A
    DataFrame result from a Series method, and a Series result from a
    DataFrame method, keep the class the method returned and receive any
    metadata they do not already have.

    ``None``, non-pandas results, and the input object itself are
    returned unchanged. Exact ``DataFrame`` and ``Series`` inputs keep
    the ``attrs`` the method produced. When rebuilding drops those
    ``attrs``, the method's keys are put back and win over the caller's
    keys. A constructor or finalizer that raises leaves ``result``
    unchanged. ``source`` is not mutated.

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
        if rebuilt is keep_method_result:
            return result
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
        context, so an error there is also passed to ``__exit__``.
        A subclass constructor or finalizer that raises does not:
        the method's own result is returned instead.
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
