"""Reference pipelines implemented with public backend-library APIs.

Package-wide boundary: no OmniAD imports, adapters, fitted state or helpers.
References own preprocessing, training, calibration and prediction. Modules
may reuse other native pipelines but must not depend on candidate providers.
"""
