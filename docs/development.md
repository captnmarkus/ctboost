# Development

## Install from source

From a checkout, build and install CTBoost with:

```bash
python -m pip install .
```

For an editable checkout with the test dependencies:

```bash
python -m pip install -e ".[dev]"
```

Force a CPU-only source build on POSIX shells with:

```bash
CMAKE_ARGS="-DCTBOOST_ENABLE_CUDA=OFF" python -m pip install .
```

On PowerShell:

```powershell
$env:CMAKE_ARGS="-DCTBOOST_ENABLE_CUDA=OFF"
python -m pip install .
```

See [GPU installation](gpu.md) before attempting a CUDA source build.

## Direct CMake build

Install the native build and test dependencies, then point CMake at the
pybind11 package installed for the active Python interpreter:

```bash
python -m pip install "pybind11>=2.12,<3" numpy pandas scikit-learn scipy pytest psutil jsonschema
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCTBOOST_BUILD_NATIVE_TESTS=ON \
  -DCTBOOST_ENABLE_CUDA=OFF \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --config Release --parallel
ctest --test-dir build --build-config Release --output-on-failure
```

CTBoost requires CMake 3.24 or newer and a C++17 compiler. Use the same Python
interpreter for dependency installation, configuration, and tests.

## Tests and distributions

Run the Python suite from the repository root after installing the editable
package. Check the extension path first, particularly if you use multiple
worktrees or have previously built another version of CTBoost.

```bash
python -c "import ctboost; print(ctboost.__version__, ctboost._core.__file__)"
python -m pytest tests/test_numerical_invariants.py tests/test_snapshot_ctr.py tests/test_distributed_alignment.py tests/test_pandas_category_alignment.py -q
python -m pytest tests -q
```

Build a source distribution with the `build` frontend:

```bash
python -m pip install build
python -m build --sdist
```

## Publishing a release

The five version declarations checked by the release workflow are in
`pyproject.toml`, `CMakeLists.txt`, `ctboost/_version.py`,
`bindings/R/ctboost/DESCRIPTION`, and `bindings/jvm/pom.xml`.
Update the version, release page, release index, and the default version and
release notes path in the Publish workflow together.

Confirm `ctboost/_categorical_codes.py` and `src/core/distributed_filesystem.hpp`
are tracked. Verify the archive checks with
`python -m pytest tests/test_release_packaging.py -q`. For a build-only
rehearsal, use the Publish workflow on the release branch with the matching
version and leave publication disabled.

After CI passes, pushing the corresponding `vX.Y.Z` tag starts the release.
GitHub Actions builds and validates the wheel matrix and source distribution,
then publishes those files to PyPI and the GitHub release. Documentation
deploys when the documentation changes reach `master`. [Publish workflow](https://github.com/captnmarkus/ctboost/blob/master/.github/workflows/publish.yml)

## Project layout

```text
ctboost/       Python API surface
include/       public C++ headers
src/core/      core training, data, objectives, trees, and statistics
src/bindings/  pybind11 extension bindings
cuda/          optional CUDA backend
tests/         Python test suite
demo/          local example workflows
docs/          documentation sources
```

## Documentation

Install the pinned documentation dependencies and run the same strict build
used in CI:

```bash
python -m pip install --requirement requirements-docs.txt
python -m mkdocs build --strict
```

Prepared-feature portable inference has separate conformance suites:

```bash
mvn --file bindings/jvm/pom.xml test
R CMD build bindings/R/ctboost
R CMD check --no-manual --no-build-vignettes ctboost_*.tar.gz
```

Both consume the shared artifacts in `tests/export_conformance`.

For a local preview with automatic rebuilding:

```bash
python -m mkdocs serve
```
