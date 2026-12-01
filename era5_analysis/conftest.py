# The scripts in this directory are analysis pipelines, not tests: they read
# their inputs when imported. The repository runs pytest with
# --doctest-modules, which imports every Python file it finds, so keep pytest
# out of this directory.
collect_ignore_glob = ["*.py"]
