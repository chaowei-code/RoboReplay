# Public repository boundary

Allowed: generic architecture, simulation implementation, synthetic tests,
placeholder configuration schemas and documentation that contains no measured
hardware data.

Keep outside this repository: measured calibration matrices (including values
embedded in Markdown or scripts), installation-specific transforms, recordings,
internal skills and experiment histories, credentials, private device endpoints,
operator approvals, customer artifacts and hardware command transports.

Generated model files, trajectories and reports belong under ignored data/ or
outputs/. .gitignore is not a confidentiality guarantee: inspect staged content
and Git history before publishing. Do not migrate an internal repository's history.

The Galaxea adapter references separately supplied GMR model assets. Preserve
upstream attribution and licenses when reusing or distributing third-party assets.
No project license is selected by this initial publication; the owner must choose
an appropriate license before describing the repository as licensed open source.
