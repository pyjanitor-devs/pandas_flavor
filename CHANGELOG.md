# Changelog

## [Unreleased]

-   Preserve `_metadata` and `attrs` on DataFrames and Series returned by registered methods (#54). Subclass results are rebuilt with `_constructor` and `__finalize__`. A same-kind plain DataFrame or Series, including one passed in as an argument, is rebuilt as the caller's subclass. A frame the method already built is copied before metadata is added. Errors from the subclass constructor, `__finalize__`, or that copy propagate to the caller.
-   `handle_end_method_call` receives the DataFrame or Series after metadata preservation, which can be a rebuilt subclass. Preservation runs inside the tracing context, so an error there is passed to `__exit__`.

## [v0.8.1] - 2025-11-22

## [v0.8.0] - 2025-11-22

-   rename register_groupby_method to register_dataframe_groupby_method. Added register_series_groupby_method. @samukweku

## [v0.7.0] - 2025-04-11

## [v0.6.0] - 2023-07-08

## [v0.5.0] - 2023-02-03

-   [ENH] Enable callbacks for pandas DataFrame and Series accessors. (@asmirnov69)

[Unreleased]: https://github.com/pyjanitor-devs/pandas_flavor/compare/v0.8.1...HEAD

[v0.8.1]: https://github.com/pyjanitor-devs/pandas_flavor/compare/v0.8.0...v0.8.1

[v0.8.0]: https://github.com/pyjanitor-devs/pandas_flavor/compare/v0.7.0...v0.8.0

[v0.7.0]: https://github.com/pyjanitor-devs/pandas_flavor/compare/v0.6.0...v0.7.0

[v0.6.0]: https://github.com/pyjanitor-devs/pandas_flavor/compare/v0.5.0...v0.6.0

[v0.5.0]: https://github.com/pyjanitor-devs/pandas_flavor/compare/844c5bc9bebf235bd4534badc07c0153dd01cba0...v0.5.0
